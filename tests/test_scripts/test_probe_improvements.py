"""Tests for scripts/probe_improvements.py — the parts where a mistake would leak the future."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volregime.baselines.har_rv import qlike_level_shift
from volregime.baselines.online_correction import online_level_correction
from volregime.data.range_vol import RANGE_VOL_COLUMNS, range_vol_features

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_improvements.py"
H = 21


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_improvements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _days(n):
    return pd.bdate_range("2015-01-01", periods=n)


def _bars(n, seed):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.003,
                         "low": np.minimum(open_, close) * 0.997, "close": close}, index=_days(n))


def _panel(probe, n_days=420, symbols=("AAA", "BBB", "CCC"), seed=0):
    """A panel with every column the probe's models read and a target that depends on them."""
    rng = np.random.default_rng(seed)
    columns = sorted({c for feats in probe.FEATURE_SETS.values() for c in feats})
    rows = pd.MultiIndex.from_product([_days(n_days), symbols], names=["date", "symbol"]).to_frame(index=False)
    for c in columns:
        rows[c] = rng.normal(size=len(rows))
    rows["target_rv"] = -3.0 + 0.4 * rows["log_iv21"] + 0.2 * rows["log_rv21"] + rng.normal(0, 0.3, len(rows))
    return rows


class TestEarlierWindows:
    def test_blocks_run_up_to_the_first_development_day(self, probe):
        dates = _days(1000).to_numpy()
        windows = probe.earlier_windows(dates, pd.Timestamp(dates[700]), test_size=63, horizon=H, min_train_days=200)
        assert [w[0] for w in windows] == list(range(-len(windows), 0))
        assert windows[-1][2] == pd.Timestamp(dates[699])
        for (_, start, end), (_, next_start, _) in zip(windows, windows[1:] + [(0, pd.Timestamp(dates[700]), None)]):
            block = dates[(dates >= np.datetime64(start)) & (dates <= np.datetime64(end))]
            assert len(block) == 63
            assert next_start == pd.Timestamp(dates[np.searchsorted(dates, np.datetime64(end)) + 1])

    def test_the_earliest_block_leaves_enough_days_to_train_on(self, probe):
        dates = _days(1000).to_numpy()
        windows = probe.earlier_windows(dates, pd.Timestamp(dates[700]), test_size=63, horizon=H, min_train_days=200)
        first = int(np.searchsorted(dates, np.datetime64(windows[0][1])))
        assert first - (H + 1) >= 200
        assert first - 63 - (H + 1) < 200                # one more block would not fit


class TestFeatures:
    def test_iv_change_counts_trading_days(self, probe):
        bars = {"AAA": _bars(20, 1)}
        days = bars["AAA"].index
        iv = pd.Series(np.linspace(-3.0, -2.0, 20), index=days)
        factors = pd.DataFrame({"date": days, "symbol": "AAA", "log_iv21": iv.to_numpy()}).drop(index=7)
        panel = pd.DataFrame({"date": days[10:16], "symbol": "AAA"})
        out = probe.add_iv_change(panel, factors, bars).set_index("date")["d_iv5"]
        assert out[days[13]] == pytest.approx(iv[days[13]] - iv[days[8]])
        assert np.isnan(out[days[12]])                    # day 7 has no implied vol: no change, not an older one

    def test_iv_change_keeps_symbols_apart(self, probe):
        bars = {"AAA": _bars(20, 1), "BBB": _bars(20, 2)}
        days = bars["AAA"].index
        factors = pd.concat([
            pd.DataFrame({"date": days, "symbol": "AAA", "log_iv21": np.arange(20) * 0.01}),
            pd.DataFrame({"date": days, "symbol": "BBB", "log_iv21": np.arange(20) * -0.03}),
        ])
        panel = pd.DataFrame({"date": [days[12], days[12]], "symbol": ["AAA", "BBB"]})
        out = probe.add_iv_change(panel, factors, bars).set_index("symbol")["d_iv5"]
        assert out["AAA"] == pytest.approx(0.05) and out["BBB"] == pytest.approx(-0.15)

    def test_range_features_come_from_the_symbols_own_bars(self, probe):
        bars = {"AAA": _bars(120, 1), "BBB": _bars(120, 2)}
        days = bars["AAA"].index
        panel = pd.DataFrame({"date": [days[100], days[100], days[110]], "symbol": ["AAA", "BBB", "BBB"]})
        out = probe.add_range_features(panel, bars, horizon=H)
        expected = range_vol_features(bars["BBB"], horizon=H).loc[days[110]]
        np.testing.assert_allclose(out.loc[2, RANGE_VOL_COLUMNS].to_numpy(dtype="float64"), expected.to_numpy())
        assert out.loc[0, "log_rng21"] != out.loc[1, "log_rng21"]
        assert len(out) == 3 and list(out["symbol"]) == ["AAA", "BBB", "BBB"]


class TestWalkForward:
    def _fold(self, probe, panel):
        days = np.array(sorted(panel["date"].unique()))
        return days, [(0, pd.Timestamp(days[300]), pd.Timestamp(days[362]))]

    def test_training_stops_before_the_purge(self, probe):
        """Targets of the horizon + 1 days before the test window overlap it and must not be trained on."""
        panel = _panel(probe)
        days, windows = self._fold(probe, panel)
        base = probe.walk_forward(panel, windows, H)

        in_purge = panel.copy()
        in_purge.loc[in_purge["date"] > days[300 - (H + 1)], "target_rv"] += 5.0
        purged = probe.walk_forward(in_purge, windows, H)
        for name in probe.FEATURE_SETS:
            np.testing.assert_array_equal(base[name].to_numpy(), purged[name].to_numpy())

        last_train_day = panel.copy()
        last_train_day.loc[last_train_day["date"] == days[300 - (H + 1)], "target_rv"] += 5.0
        assert not np.allclose(base["har_iv"].to_numpy(), probe.walk_forward(last_train_day, windows, H)["har_iv"].to_numpy())

    def test_only_the_test_window_is_forecast(self, probe):
        panel = _panel(probe)
        days, windows = self._fold(probe, panel)
        out = probe.walk_forward(panel, windows, H)
        assert out["date"].min() == days[300] and out["date"].max() == days[362]
        assert (out["fold"] == 0).all() and len(out) == 63 * 3

    def test_static_shift_is_fitted_on_the_training_rows(self, probe):
        panel = _panel(probe)
        days, windows = self._fold(probe, panel)
        out = probe.walk_forward(panel, windows, H)
        shift = (out["har_iv+static"] - out["har_iv"]).to_numpy()
        assert np.allclose(shift, shift[0])

        from sklearn.linear_model import LinearRegression
        train = panel[panel["date"] <= days[300 - (H + 1)]]
        feats = probe.FEATURE_SETS["har_iv"]
        fitted = LinearRegression().fit(train[feats], train["target_rv"]).predict(train[feats])
        assert shift[0] == pytest.approx(qlike_level_shift(fitted, train["target_rv"].to_numpy()))

    def test_group_static_fits_one_shift_per_group_on_the_training_rows(self, probe):
        from sklearn.linear_model import LinearRegression
        panel = _panel(probe)
        panel["flag"] = (panel["symbol"] == "AAA").astype(float)
        panel.loc[panel["flag"] == 1, "target_rv"] += 0.4                 # one group sits higher
        days, windows = self._fold(probe, panel)
        feats = {"har_iv": probe.FEATURE_SETS["har_iv"]}
        out = probe.walk_forward(panel, windows, H, feature_sets=feats, static_bases=["har_iv"], group_static={"har_iv": "flag"})

        train = panel[panel["date"] <= days[300 - (H + 1)]]
        fitted = LinearRegression().fit(train[feats["har_iv"]], train["target_rv"]).predict(train[feats["har_iv"]])
        shift = (out["har_iv+group_static"] - out["har_iv"]).to_numpy()
        for value in (0.0, 1.0):
            rows = (train["flag"] == value).to_numpy()
            expected = qlike_level_shift(fitted[rows], train["target_rv"].to_numpy()[rows])
            assert np.allclose(shift[(out["flag"] == value).to_numpy()], expected)
        assert shift[(out["flag"] == 1).to_numpy()][0] > shift[(out["flag"] == 0).to_numpy()][0] + 0.2

    def test_no_group_column_is_added_unless_asked_for(self, probe):
        panel = _panel(probe)
        _, windows = self._fold(probe, panel)
        assert not [c for c in probe.walk_forward(panel, windows, H).columns if "group_static" in c]


def _forecasts(n_days=400, n_dev=150, seed=0):
    """Out-of-sample forecasts in 50-day folds; the folds before the last `n_dev` days are numbered below zero."""
    rng = np.random.default_rng(seed)
    days = _days(n_days)
    frame = pd.DataFrame({"date": np.repeat(days, 2), "symbol": np.tile(["AAA", "BBB"], n_days)})
    position = np.repeat(np.arange(n_days), 2)
    frame["fold"] = (position - (n_days - n_dev)) // 50
    frame["har_iv"] = rng.normal(-3.0, 0.3, len(frame))
    frame["target_rv"] = frame["har_iv"] + 0.15 + rng.normal(0, 0.3, len(frame))
    return frame


class TestOnlineCorrection:
    def test_hybrid_is_a_fast_bias_with_a_slow_convexity_term(self, probe):
        preds = _forecasts()
        args = (preds["date"].to_numpy(), preds["har_iv"].to_numpy(), preds["target_rv"].to_numpy())
        fast_bias = online_level_correction(*args, horizon=H, halflife=30, kind="bias")
        slow_bias = online_level_correction(*args, horizon=H, halflife=None, kind="bias")
        slow_qlike = online_level_correction(*args, horizon=H, halflife=None, kind="qlike")
        np.testing.assert_allclose(probe.correction(preds, "har_iv", "hybrid", 30, H), fast_bias + slow_qlike - slow_bias)

    def test_plain_kinds_are_the_library_correction(self, probe):
        preds = _forecasts()
        args = (preds["date"].to_numpy(), preds["har_iv"].to_numpy(), preds["target_rv"].to_numpy())
        for kind in ("bias", "qlike"):
            np.testing.assert_allclose(probe.correction(preds, "har_iv", kind, 60, H),
                                       online_level_correction(*args, horizon=H, halflife=60, kind=kind))

    def test_selection_reads_only_the_folds_before_development(self, probe):
        preds = _forecasts()
        chosen, scores = probe.select_correction(preds, "har_iv", H)
        changed = preds.copy()
        changed.loc[changed["fold"] >= 0, "target_rv"] += np.random.default_rng(5).normal(0, 2.0, int((changed["fold"] >= 0).sum()))
        chosen_again, scores_again = probe.select_correction(changed, "har_iv", H)
        assert chosen == chosen_again
        pd.testing.assert_frame_equal(scores, scores_again)

    def test_selection_picks_the_lowest_earlier_qlike(self, probe):
        preds = _forecasts()
        chosen, scores = probe.select_correction(preds, "har_iv", H)
        assert len(scores) == len(probe.KINDS) * len(probe.HALFLIVES)
        same_halflife = scores["halflife"].isna() if chosen[1] is None else scores["halflife"] == chosen[1]
        assert scores.loc[(scores["kind"] == chosen[0]) & same_halflife, "qlike"].item() == scores["qlike"].min()


class TestDiagnostics:
    def test_error_autocorrelation_is_of_the_daily_mean_error(self, probe):
        days = _days(400)
        wave = np.sin(2 * np.pi * np.arange(400) / 40)               # a daily error that repeats every 40 days
        preds = pd.DataFrame({"date": np.repeat(days, 2), "har_iv": 0.0,
                              "target_rv": np.repeat(wave, 2) + np.tile([0.5, -0.5], 400)})   # symbol noise averages out
        out = probe.error_autocorrelation(preds, "har_iv", lags=[20, 40])
        assert out[40] == pytest.approx(1.0, abs=1e-6) and out[20] == pytest.approx(-1.0, abs=1e-6)

    def test_oracle_shift_leaves_no_level_error_in_any_fold(self, probe):
        preds = _forecasts()
        oracle = probe.with_oracle_fold_shift(preds, "har_iv")
        for _, rows in preds.assign(oracle=oracle).groupby("fold"):
            assert qlike_level_shift(rows["oracle"].to_numpy(), rows["target_rv"].to_numpy()) == pytest.approx(0.0, abs=1e-9)
            shift = (rows["oracle"] - rows["har_iv"]).to_numpy()
            assert np.allclose(shift, qlike_level_shift(rows["har_iv"].to_numpy(), rows["target_rv"].to_numpy()))
