"""Tests for scripts/probe_earnings.py — joining earnings flags to the samples, and the group diagnostics."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volregime.data.earnings import EARNINGS_COLUMNS

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_earnings.py"
H = 21


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_earnings", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bars(days):
    return pd.DataFrame({"close": np.linspace(100.0, 110.0, len(days))}, index=days)


class TestAddEarningsFlags:
    def _inputs(self):
        days = pd.bdate_range("2021-01-04", periods=80)
        bars = {"AAA": _bars(days), "BBB": _bars(days), "ETF": _bars(days)}
        earnings = pd.DataFrame({
            "symbol": ["AAA", "BBB"],
            "announced": [days[40] + pd.Timedelta(hours=7), days[40] + pd.Timedelta(hours=17)],   # before the open / after the close
        })
        panel = pd.MultiIndex.from_product([days[[25, 40, 41]], ["AAA", "BBB", "ETF"]], names=["date", "symbol"]).to_frame(index=False)
        return days, bars, earnings, panel

    def test_each_symbol_gets_its_own_events(self, probe):
        days, bars, earnings, panel = self._inputs()
        out = probe.add_earnings_flags(panel, bars, earnings, H).set_index(["symbol", "date"])
        assert out.loc[("AAA", days[25]), "earn_next"] == 1 and out.loc[("BBB", days[25]), "earn_next"] == 1
        assert out.loc[("AAA", days[40]), "earn_past5"] == 1          # AAA reacted on day 40
        assert out.loc[("BBB", days[40]), "earn_past5"] == 0 and out.loc[("BBB", days[40]), "earn_next"] == 1
        assert out.loc[("BBB", days[41]), "earn_past5"] == 1          # BBB reacted a day later

    def test_a_symbol_without_earnings_has_no_flags(self, probe):
        days, bars, earnings, panel = self._inputs()
        out = probe.add_earnings_flags(panel, bars, earnings, H)
        assert (out.loc[out["symbol"] == "ETF", EARNINGS_COLUMNS].to_numpy() == 0).all()

    def test_rows_are_kept_as_they_are(self, probe):
        days, bars, earnings, panel = self._inputs()
        shuffled = panel.sample(frac=1.0, random_state=0).reset_index(drop=True)
        out = probe.add_earnings_flags(shuffled, bars, earnings, H)
        pd.testing.assert_frame_equal(out[["date", "symbol"]], shuffled[["date", "symbol"]])
        assert not out[EARNINGS_COLUMNS].isna().any().any()

    def test_interactions_are_flag_times_level(self, probe):
        days, bars, earnings, panel = self._inputs()
        panel = panel.assign(log_iv21=-2.5, log_rv21=-3.0)
        out = probe.add_interactions(probe.add_earnings_flags(panel, bars, earnings, H))
        np.testing.assert_allclose(out["earn_next_x_iv"], out["earn_next"] * -2.5)
        np.testing.assert_allclose(out["earn_past21_x_rv"], out["earn_past21"] * -3.0)


class TestWalkForwardFeatureSets:
    def test_the_shared_walk_forward_takes_this_probes_models(self, probe):
        rng = np.random.default_rng(0)
        days = pd.bdate_range("2015-01-01", periods=420)
        panel = pd.MultiIndex.from_product([days, ["AAA", "BBB", "CCC"]], names=["date", "symbol"]).to_frame(index=False)
        for column in sorted({c for feats in probe.FEATURE_SETS.values() for c in feats}):
            panel[column] = rng.normal(size=len(panel))
        panel["target_rv"] = -3.0 + 0.4 * panel["log_iv21"] + 0.3 * panel["earn_next"] + rng.normal(0, 0.3, len(panel))
        windows = [(0, days[300], days[362])]
        out = probe.walk_forward(panel, windows, H, feature_sets=probe.FEATURE_SETS, static_bases=probe.STATIC_BASES)
        assert set(probe.FEATURE_SETS) <= set(out.columns)
        assert {f"{name}+static" for name in probe.STATIC_BASES} <= set(out.columns)
        assert not any(c.endswith("+static") and c[:-7] not in probe.STATIC_BASES for c in out.columns)
        # a model that sees the flag forecasts a target that depends on it better
        error = lambda name: float(((out[name] - out["target_rv"]) ** 2).mean())
        assert error("har_iv_earn") < error("har_iv")


class TestErrorByGroup:
    def test_mean_log_error_per_group(self, probe):
        preds = pd.DataFrame({"earn_next": [0, 0, 1, 1], "target_rv": [-3.0, -3.0, -2.0, -2.0],
                              "m1": [-2.9, -2.7, -2.5, -2.5], "m2": [-3.0, -3.0, -2.0, -2.0]})
        out = probe.error_by_group(preds, ["m1", "m2"], "earn_next")
        assert out.loc[0, "m1"] == pytest.approx(0.2) and out.loc[1, "m1"] == pytest.approx(-0.5)   # forecast - target
        assert out.loc[0, "m2"] == pytest.approx(0.0) and out.loc[0, "rows"] == 2
        assert out.loc[1, "target_rv"] == pytest.approx(-2.0)
