"""Tests for scripts/bridge_check.py — do two option sources give the same 30-day implied vol?"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bridge_check.py"


@pytest.fixture(scope="module")
def bridge():
    spec = importlib.util.spec_from_file_location("bridge_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iv(values, symbol="AAA", start="2025-02-03"):
    days = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame({"date": days, "symbol": symbol, "log_iv21": values})


class TestCompare:
    def test_the_difference_is_new_minus_old_on_the_days_both_have(self, bridge):
        old = _iv([-3.00, -3.10, -3.20, -3.30])
        new = _iv([-2.98, -3.07, -3.20])                               # one day fewer
        out = bridge.compare(new, old, tolerance=0.03)
        assert out["symbol_days"] == 3 and out["only_in_new"] == 0 and out["only_in_old"] == 1
        assert out["mean_difference"] == pytest.approx((0.02 + 0.03 + 0.0) / 3)
        assert out["mean_absolute_difference"] == pytest.approx((0.02 + 0.03 + 0.0) / 3)

    def test_it_passes_when_the_mean_difference_is_inside_the_tolerance(self, bridge):
        old = _iv([-3.0] * 5)
        assert bridge.compare(_iv([-2.98] * 5), old, tolerance=0.03)["passes"] is True
        assert bridge.compare(_iv([-2.96] * 5), old, tolerance=0.03)["passes"] is False
        assert bridge.compare(_iv([-3.04] * 5), old, tolerance=0.03)["passes"] is False

    def test_offsetting_errors_pass_but_show_in_the_absolute_difference(self, bridge):
        out = bridge.compare(_iv([-2.9, -3.1, -2.9, -3.1]), _iv([-3.0] * 4), tolerance=0.03)
        assert out["passes"] is True and out["mean_absolute_difference"] == pytest.approx(0.1)
        assert out["share_within_tolerance"] == 0.0

    def test_each_symbol_is_reported(self, bridge):
        new = pd.concat([_iv([-2.99] * 3, "AAA"), _iv([-2.90] * 3, "BBB")])
        old = pd.concat([_iv([-3.00] * 3, "AAA"), _iv([-3.00] * 3, "BBB")])
        out = bridge.compare(new, old, tolerance=0.03)
        assert out["by_symbol"]["AAA"] == pytest.approx(0.01) and out["by_symbol"]["BBB"] == pytest.approx(0.10)

    def test_nothing_in_common_is_an_error(self, bridge):
        with pytest.raises(ValueError, match="no symbol-day in common"):
            bridge.compare(_iv([-3.0], "AAA"), _iv([-3.0], "BBB"), tolerance=0.03)


class TestExpiryPattern:
    def test_counts_expiries_and_their_distance_per_symbol_day(self, bridge):
        day = pd.Timestamp("2025-02-03")
        rows = []
        for symbol, outs in (("AAA", (16, 23, 37, 51)), ("BBB", (14, 44, 65))):
            for out in outs:
                rows += [{"date": day, "act_symbol": symbol, "expiration": day + pd.Timedelta(days=out), "strike": k} for k in (95.0, 100.0)]
        pattern = bridge.expiry_pattern(pd.DataFrame(rows))
        assert pattern["symbol_days"] == 2 and pattern["expiries_per_symbol_day"] == {"min": 3, "median": 3.5, "max": 4}
        assert pattern["days_to_expiry"] == {"min": 14, "max": 65}
        assert pattern["rows_per_symbol_day"]["max"] == 8


def _listed(days_out, symbol="AAA", n_days=3):
    days = pd.bdate_range("2025-02-03", periods=n_days)
    return pd.DataFrame([{"date": day, "act_symbol": symbol, "expiration": day + pd.Timedelta(days=out), "strike": strike}
                         for day in days for out in days_out for strike in (95.0, 100.0)])


class TestShareKept:
    BANDS = ((10, 20, 14), (21, 34, 28), (35, 45, 42), (46, 66, 56))

    def test_a_source_with_one_expiry_per_band_is_kept_whole(self, bridge):
        assert bridge.share_kept(_listed((13, 30, 58)), self.BANDS) == 1.0

    def test_extra_expiries_lower_the_share(self, bridge):
        """Six expiries a day; 23 loses to 30 in its band and 9 is in no band, so four of six stay."""
        assert bridge.share_kept(_listed((9, 16, 23, 30, 44, 58)), self.BANDS) == pytest.approx(4 / 6)

    def test_expiries_are_counted_per_symbol(self, bridge):
        """Two symbols with different lists on the same days: one symbol's expiries must not crowd out the other's."""
        both = pd.concat([_listed((13, 30), "AAA"), _listed((16, 27), "BBB")], ignore_index=True)
        assert bridge.share_kept(both, self.BANDS) == 1.0
