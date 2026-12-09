"""Tests for data/surface_factors.py (delta-selected, spot-free surface summaries)."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.surface_factors import (
    FACTOR_COLUMNS, _constant_maturity, delta_surface_factors, trailing_rv_features, vol_history_from_atm_iv,
)

DAY = pd.Timestamp("2020-03-02")


def _per_expiry(rows):
    return pd.DataFrame(rows, columns=["date", "dte", "iv"])


class TestConstantMaturity:
    def test_flat_term_structure_is_unchanged(self):
        out = _constant_maturity(_per_expiry([(DAY, 20, 0.25), (DAY, 40, 0.25)]), 30)
        assert out.loc[DAY] == pytest.approx(0.25)

    def test_interpolates_linearly_in_total_variance(self):
        out = _constant_maturity(_per_expiry([(DAY, 20, 0.20), (DAY, 40, 0.30)]), 30)
        total_variance = (0.20 ** 2 * 20 + 0.30 ** 2 * 40) / 2      # halfway between the two expiries
        assert out.loc[DAY] == pytest.approx(np.sqrt(total_variance / 30))

    def test_exact_expiry_is_returned_as_is(self):
        out = _constant_maturity(_per_expiry([(DAY, 30, 0.22), (DAY, 60, 0.40)]), 30)
        assert out.loc[DAY] == pytest.approx(0.22)

    def test_single_side_within_tolerance_is_used(self):
        out = _constant_maturity(_per_expiry([(DAY, 45, 0.33)]), 30)
        assert out.loc[DAY] == pytest.approx(0.33)

    def test_single_side_too_far_is_dropped(self):
        assert _constant_maturity(_per_expiry([(DAY, 150, 0.33)]), 30).empty
        assert _constant_maturity(_per_expiry([(DAY, 8, 0.33)]), 30).empty


def _chain(atm=0.30, put25=0.36, call25=0.28, far=0.33):
    def option(dte, call_put, iv, delta):
        return {"date": DAY, "expiration": DAY + pd.Timedelta(days=dte), "call_put": call_put, "iv": iv, "delta": delta}
    return pd.DataFrame([
        option(30, "C", atm, 0.52), option(30, "P", atm, -0.48),
        option(30, "P", put25, -0.25), option(30, "C", call25, 0.25),
        option(91, "C", far, 0.50),
        option(30, "C", 0.90, 0.05),          # far out of the money: must be ignored
    ])


class TestDeltaSurfaceFactors:
    def test_columns_and_values(self):
        out = delta_surface_factors(_chain())
        assert list(out.columns) == ["date"] + FACTOR_COLUMNS
        row = out.iloc[0]
        assert row["atm_iv"] == pytest.approx(0.30)
        assert row["log_iv21"] == pytest.approx(np.log(0.30 * np.sqrt(21 / 252)))
        assert row["term_slope"] == pytest.approx(np.log(0.33 / 0.30))
        assert row["skew"] == pytest.approx((0.36 - 0.28) / 0.30)
        assert row["fly"] == pytest.approx((0.36 + 0.28) / 2 / 0.30 - 1)

    def test_needs_no_spot_or_strike(self):
        chain = _chain()
        assert "strike" not in chain.columns and "spot" not in chain.columns
        assert len(delta_surface_factors(chain)) == 1

    def test_missing_wings_give_nan_not_an_error(self):
        chain = _chain()
        out = delta_surface_factors(chain[chain["delta"].abs() > 0.4])
        assert np.isnan(out["skew"].iloc[0]) and out["atm_iv"].iloc[0] == pytest.approx(0.30)

    def test_empty_chain_returns_typed_empty_frame(self):
        out = delta_surface_factors(_chain().iloc[0:0])
        assert out.empty and out["atm_iv"].dtype == np.float64


class TestTrailingRV:
    def test_constant_absolute_return(self):
        r = pd.Series(np.tile([0.01, -0.01], 50))
        out = trailing_rv_features(r, horizon=21)
        for window in (5, 21, 63):
            assert out[f"log_rv{window}"].iloc[-1] == pytest.approx(np.log(0.01 * np.sqrt(21)))
        assert out["abs_r1"].iloc[-1] == pytest.approx(0.01 * np.sqrt(21))

    def test_uses_only_past_and_current_returns(self):
        r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 200))
        base = trailing_rv_features(r).iloc[100]
        changed = r.copy(); changed.iloc[101:] = 0.5        # the future changes ...
        assert trailing_rv_features(changed).iloc[100].equals(base)   # ... the row for t does not


class TestVolHistory:
    def _series(self, n=300):
        dates = pd.bdate_range("2019-01-01", periods=n)
        iv = pd.Series(np.linspace(0.20, 0.30, n), index=dates)
        iv.iloc[150] = 0.90                               # one spike: the trailing-year high
        prices = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, n))), index=dates)
        return iv, prices

    def test_schema_and_current_values(self):
        iv, prices = self._series()
        out = vol_history_from_atm_iv(iv, prices, "XYZ")
        assert len(out) == len(iv) and (out["act_symbol"] == "XYZ").all()
        assert out["iv_current"].iloc[-1] == pytest.approx(iv.iloc[-1])
        assert out["iv_week_ago"].iloc[-1] == pytest.approx(iv.iloc[-6])
        assert out["iv_month_ago"].iloc[-1] == pytest.approx(iv.iloc[-22])

    def test_year_high_and_its_date(self):
        iv, prices = self._series()
        out = vol_history_from_atm_iv(iv, prices, "XYZ").set_index("date")
        assert out["iv_year_high"].iloc[-1] == pytest.approx(0.90)
        assert out["iv_year_high_date"].iloc[-1] == iv.index[150]
        assert out["iv_year_high"].iloc[100] == pytest.approx(iv.iloc[100])    # before the spike: no look-ahead

    def test_historical_vol_is_trailing_21_day(self):
        iv, prices = self._series()
        out = vol_history_from_atm_iv(iv, prices, "XYZ")
        expected = np.log(prices / prices.shift(1)).rolling(21).std().iloc[-1] * np.sqrt(252)
        assert out["hv_current"].iloc[-1] == pytest.approx(expected)
