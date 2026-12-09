"""Tests for scripts/probe_flow.py — reading the raw option files inside the allowed dates, and the choice of horizon."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_flow.py"
FILTERS = {"min_bid": 0.05, "max_spread_pct": 0.50, "min_iv": 0.02, "max_iv": 5.0, "min_delta_abs": 0.02, "max_delta_abs": 0.98}


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_flow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw_file(folder, name, days, extra_columns=True):
    rng = np.random.default_rng(0)
    rows = []
    for day in days:
        for days_out in (3, 10, 24):
            for kind, delta in (("call", 0.5), ("put", -0.5)):
                rows.append({"contract_id": f"{name}{len(rows)}", "date": day, "expiration": day + pd.Timedelta(days=days_out), "type": kind,
                             "bid": 1.0, "ask": 1.1, "volume": int(rng.integers(1, 900)), "open_interest": int(rng.integers(1, 9000)),
                             "implied_volatility": float(rng.uniform(0.2, 0.5)), "delta": delta, "gamma": float(rng.uniform(0.01, 0.2))})
    frame = pd.DataFrame(rows)
    path = folder / f"{name.lower()}.parquet"
    frame.to_parquet(path, index=False, row_group_size=50)                     # several row groups, days split across them
    return path, frame


class TestReadPieces:
    def test_every_row_inside_the_dates_is_read_once(self, probe, tmp_path):
        days = pd.bdate_range("2021-01-04", periods=40)
        path, frame = _raw_file(tmp_path, "AAA", days)
        pieces = list(probe.read_pieces(path, start=None, end=days[-1]))
        assert len(pieces) > 1 and sum(len(p) for p in pieces) == len(frame)

    def test_no_row_after_the_end_date_is_read(self, probe, tmp_path):
        days = pd.bdate_range("2021-01-04", periods=40)
        path, _ = _raw_file(tmp_path, "AAA", days)
        read = pd.concat(probe.read_pieces(path, start=None, end=days[22]))         # a Wednesday: the next day has rows too
        assert read["date"].max() == days[22] and read["date"].nunique() == 23

    def test_no_row_before_the_start_date_is_read(self, probe, tmp_path):
        days = pd.bdate_range("2021-01-04", periods=40)
        path, _ = _raw_file(tmp_path, "AAA", days)
        read = pd.concat(probe.read_pieces(path, start=days[10], end=days[-1]))
        assert read["date"].min() == days[10]


class TestBuildFeatures:
    def test_one_table_for_all_symbols_ending_at_the_end_date(self, probe, tmp_path):
        days = pd.bdate_range("2021-01-04", periods=90)
        for name in ("AAA", "BBB"):
            _raw_file(tmp_path, name, days)
        out = probe.build_features(tmp_path, ["AAA", "BBB"], FILTERS, valid_from={"BBB": "2021-02-01"}, end=days[79])
        assert list(out.columns) == ["date", "symbol", "log_iv7"] + probe.FLOW_COLUMNS
        assert out["date"].max() == days[79]
        assert out[out["symbol"] == "AAA"]["date"].min() == days[0]
        assert out[out["symbol"] == "BBB"]["date"].min() == pd.Timestamp("2021-02-01")

    def test_the_short_implied_vol_is_in_logs_of_five_day_units(self, probe, tmp_path):
        from volregime.data.option_flow import symbol_features
        days = pd.bdate_range("2021-01-04", periods=20)
        _, frame = _raw_file(tmp_path, "AAA", days)
        out = probe.build_features(tmp_path, ["AAA"], FILTERS, valid_from=None, end=days[-1])
        iv7 = symbol_features([frame], FILTERS)["iv7"].to_numpy()
        np.testing.assert_allclose(out["log_iv7"].to_numpy(), np.log(iv7 * np.sqrt(5 / 252)))

    def test_a_symbol_without_a_file_is_an_error(self, probe, tmp_path):
        with pytest.raises(FileNotFoundError, match="CCC"):
            probe.build_features(tmp_path, ["CCC"], FILTERS, valid_from=None, end=pd.Timestamp("2021-03-01"))


class TestHorizonChoice:
    def _preds(self, candidate_sd):
        rng = np.random.default_rng(1)
        n = 6000
        frame = pd.DataFrame({"fold": np.repeat([-3, -2, -1, 0, 1, 2], n // 6), "target_rv": rng.normal(-3.0, 0.3, n)})
        frame["ref+static"] = frame["target_rv"] + rng.normal(0, 0.30, n)
        frame["cand+static"] = frame["target_rv"] + rng.normal(0, candidate_sd, n)
        return frame

    def test_the_gain_is_the_fold_mean_qlike_difference_before_development(self, probe):
        from volregime.evaluation.stat_tests import per_sample_qlike
        preds = self._preds(0.20)
        before = preds[preds["fold"] < 0]
        loss = lambda c: pd.Series(per_sample_qlike(before[c].to_numpy(), before["target_rv"].to_numpy())).groupby(before["fold"].to_numpy()).mean().mean()
        assert probe.earlier_gain(preds, "cand", "ref") == pytest.approx(loss("ref+static") - loss("cand+static"))
        assert probe.earlier_gain(preds, "cand", "ref") > 0

    def test_development_folds_play_no_part_in_the_gain(self, probe):
        preds = self._preds(0.40)
        dev = preds["fold"] >= 0
        preds.loc[dev, "cand+static"] = preds.loc[dev, "target_rv"]
        assert probe.earlier_gain(preds, "cand", "ref") < 0

    def test_the_horizon_with_the_larger_gain_is_picked(self, probe):
        assert probe.pick_horizon({5: 0.002, 21: 0.004}) == 21
        assert probe.pick_horizon({5: -0.001, 21: -0.003}) == 5
