"""Tests for scripts/probe_horizons.py — the target at another horizon, the rows of a comparison, the level choice."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_horizons.py"


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_horizons", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _returns(n=30):
    days = pd.bdate_range("2021-01-04", periods=n)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"date": np.tile(days, 2), "symbol": np.repeat(["AAA", "BBB"], n),
                         "log_return": np.concatenate([rng.normal(0, 0.01, n), rng.normal(0, 0.03, n)])})


class TestWithHorizonTarget:
    def _panel(self, returns):
        panel = returns[["date", "symbol"]].sort_values(["date", "symbol"]).reset_index(drop=True)
        return panel.assign(log_iv21=-3.0, target_rv=99.0)

    def test_each_symbol_gets_the_target_of_its_own_returns(self, probe):
        returns = _returns()
        out = probe.with_horizon_target(self._panel(returns), returns, 5)
        for symbol in ("AAA", "BBB"):
            r = returns[returns["symbol"] == symbol].set_index("date")["log_return"]
            row = out[(out["symbol"] == symbol) & (out["date"] == r.index[10])]
            assert row["target_rv"].iloc[0] == pytest.approx(np.log(np.sqrt((r.iloc[11:16] ** 2).sum())))

    def test_the_stored_target_is_replaced_and_nothing_else_moves(self, probe):
        returns = _returns()
        panel = self._panel(returns)
        out = probe.with_horizon_target(panel, returns, 5)
        assert (out["target_rv"].dropna() != 99.0).all()
        pd.testing.assert_frame_equal(out[["date", "symbol", "log_iv21"]], panel[["date", "symbol", "log_iv21"]])

    def test_the_order_of_the_return_rows_does_not_matter(self, probe):
        returns = _returns()
        panel = self._panel(returns)
        shuffled = returns.sample(frac=1.0, random_state=3).reset_index(drop=True)
        pd.testing.assert_frame_equal(probe.with_horizon_target(panel, shuffled, 5), probe.with_horizon_target(panel, returns, 5))

    def test_days_without_five_future_returns_have_no_target(self, probe):
        returns = _returns()
        out = probe.with_horizon_target(self._panel(returns), returns, 5)
        last_days = np.sort(returns["date"].unique())[-5:]
        assert out[out["date"].isin(last_days)]["target_rv"].isna().all()
        assert out[~out["date"].isin(last_days)]["target_rv"].notna().all()


class TestCompleteRows:
    def test_a_row_missing_any_models_input_or_the_target_is_dropped_for_all(self, probe):
        panel = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [1.0, 2.0, np.nan, 4.0],
                              "unused": [np.nan] * 4, "target_rv": [0.1, 0.2, 0.3, np.nan]})
        out = probe.complete_rows(panel, {"small": ["a"], "large": ["a", "b"]})
        assert out["a"].tolist() == [1.0] and list(out.index) == [0]


class TestChooseLevel:
    def _earlier(self, group_is_better):
        rng = np.random.default_rng(1)
        n = 4000
        frame = pd.DataFrame({"fold": np.repeat([-2, -1, 0, 1], n // 4), "target_rv": rng.normal(-3.0, 0.3, n)})
        frame["m+static"] = frame["target_rv"] + rng.normal(0, 0.30, n)
        frame["m+group_static"] = frame["target_rv"] + rng.normal(0, 0.20 if group_is_better else 0.40, n)
        return frame

    def test_takes_the_group_constants_when_they_score_better_before_development(self, probe):
        assert probe.choose_level(self._earlier(True), "m") == "m+group_static"

    def test_keeps_the_single_constant_otherwise(self, probe):
        assert probe.choose_level(self._earlier(False), "m") == "m+static"

    def test_development_folds_play_no_part(self, probe):
        rng = np.random.default_rng(2)
        n = 4000
        frame = pd.DataFrame({"fold": np.repeat([-2, -1, 0, 1], n // 4), "target_rv": rng.normal(-3.0, 0.3, n)})
        frame["m+static"] = frame["target_rv"] + rng.normal(0, 0.30, n)
        frame["m+group_static"] = frame["target_rv"] + rng.normal(0, 0.33, n)   # a little worse before development
        dev = frame["fold"] >= 0
        frame.loc[dev, "m+group_static"] = frame.loc[dev, "target_rv"]          # and perfect in development
        assert probe.choose_level(frame, "m") == "m+static"


class TestRunHypothesis:
    """Only the test of a hypothesis gets a verdict; a row reported beside it is described, never judged."""

    def _run(self, probe):
        rng = np.random.default_rng(3)
        days = pd.bdate_range("2015-01-02", periods=900)
        names = ["AAA", "BBB", "CCC"]
        panel = pd.DataFrame({"date": np.repeat(days, 3), "symbol": np.tile(names, len(days))})
        level = np.repeat(np.cumsum(rng.normal(0, 0.03, len(days))), 3) - 3.0
        for column in ("log_rv5", "log_rv21", "log_rv63"):
            panel[column] = level + rng.normal(0, 0.15, len(panel))
        panel["abs_r1"] = np.abs(rng.normal(0, 0.05, len(panel)))
        panel["log_iv21"] = level + rng.normal(0, 0.05, len(panel))
        panel["flag"] = rng.integers(0, 2, len(panel)).astype(float)
        panel["target_rv"] = level + 0.05 * panel["flag"] + rng.normal(0, 0.1, len(panel))
        har = ["log_rv5", "log_rv21", "log_rv63", "abs_r1"]
        spec = {"question": "Does the flag help?", "candidate": "cand", "reference": "har_iv", "group": "flag",
                "models": {"har": har, "har_iv": har + ["log_iv21"], "cand": har + ["log_iv21", "flag"]}, "also": [("cand", "har")]}
        windows = lambda first, count, start: [(start + k, days[first + 63 * k], days[first + 63 * (k + 1) - 1]) for k in range(count)]
        return probe.run_hypothesis("HX", spec, panel, windows(400, 2, -2), windows(530, 4, 0), 5)[1]

    def test_the_test_has_a_verdict(self, probe):
        assert self._run(probe)["primary"]["verdict"] in {"KEPT", "NO GAIN", "INCONCLUSIVE"}

    def test_descriptive_rows_and_the_variant_not_chosen_have_none(self, probe):
        result = self._run(probe)
        assert all("verdict" not in row for row in result["descriptive"].values())
        assert "verdict" not in result["level_choice"]["single_constant"]
        assert result["descriptive"]["cand+static vs har+static"]["gain"] > 0
