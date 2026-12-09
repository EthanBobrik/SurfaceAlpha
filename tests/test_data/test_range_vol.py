"""Tests for data/range_vol.py — volatility from each day's open, high, low and close."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.range_vol import (
    RANGE_VOL_COLUMNS, daily_range_variance, garman_klass_variance, range_vol_features,
)


def _ohlc(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype="float64")


def _random_ohlc(n, seed=0):
    """Valid bars: the high and the low bracket the open and the close."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})


class TestGarmanKlass:
    def test_known_value(self):
        bars = _ohlc([[100, 110, 95, 105]])
        # 0.5 * ln(110/95)^2 - (2 ln 2 - 1) * ln(105/100)^2
        assert garman_klass_variance(bars).iloc[0] == pytest.approx(0.0098266, rel=1e-4)

    def test_a_day_without_a_range_has_no_variance(self):
        assert garman_klass_variance(_ohlc([[50, 50, 50, 50]])).iloc[0] == 0.0

    def test_is_never_negative(self):
        assert (garman_klass_variance(_random_ohlc(500)) >= 0).all()

    def test_recovers_the_variance_of_a_simulated_day(self):
        """Many days of a driftless random walk with a known daily variance, sampled finely."""
        rng = np.random.default_rng(1)
        sigma, steps, days = 0.01, 2000, 1500
        paths = np.cumsum(rng.normal(0, sigma / np.sqrt(steps), size=(days, steps)), axis=1)
        bars = pd.DataFrame({"open": 1.0, "high": np.exp(np.maximum(paths.max(axis=1), 0.0)),
                             "low": np.exp(np.minimum(paths.min(axis=1), 0.0)), "close": np.exp(paths[:, -1])})
        assert garman_klass_variance(bars).mean() == pytest.approx(sigma ** 2, rel=0.08)


class TestDailyRangeVariance:
    def test_adds_the_overnight_gap(self):
        bars = _ohlc([[100, 100, 100, 100], [110, 110, 110, 110]])     # flat days, a 10% gap between them
        assert daily_range_variance(bars).iloc[1] == pytest.approx(np.log(1.1) ** 2)

    def test_the_first_day_has_no_previous_close(self):
        assert np.isnan(daily_range_variance(_random_ohlc(5)).iloc[0])

    def test_price_scale_does_not_matter(self):
        """A split-adjusted series (every price divided by the same number) gives the same answer."""
        bars = _random_ohlc(50)
        pd.testing.assert_series_equal(daily_range_variance(bars), daily_range_variance(bars / 4.0))


class TestRangeVolFeatures:
    def test_columns_and_index(self):
        bars = _random_ohlc(100)
        out = range_vol_features(bars)
        assert list(out.columns) == RANGE_VOL_COLUMNS == ["log_rng5", "log_rng21", "log_rng63"]
        assert out.index.equals(bars.index)

    def test_units_are_the_forecast_horizon(self):
        """A constant daily variance v reads log(sqrt(21 v)), the same units as the trailing realised-vol terms."""
        n = 80
        close = 100.0 * np.exp(0.01 * np.arange(n))          # every day: +1% overnight, flat intraday
        bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
        out = range_vol_features(bars, horizon=21)
        assert out["log_rng5"].iloc[-1] == pytest.approx(np.log(np.sqrt(21 * 0.01 ** 2)))
        assert out["log_rng63"].iloc[-1] == pytest.approx(np.log(np.sqrt(21 * 0.01 ** 2)))

    def test_a_window_needs_all_its_days(self):
        out = range_vol_features(_random_ohlc(100))
        assert out["log_rng5"].iloc[:5].isna().all() and np.isfinite(out["log_rng5"].iloc[5])
        assert out["log_rng63"].iloc[:63].isna().all() and np.isfinite(out["log_rng63"].iloc[63])

    def test_uses_nothing_after_the_date(self):
        bars = _random_ohlc(120)
        later = bars.copy()
        later.iloc[90:] *= 1.5                                 # change everything from day 90 on
        before, after = range_vol_features(bars), range_vol_features(later)
        pd.testing.assert_frame_equal(before.iloc[:90], after.iloc[:90])
        assert not np.allclose(before.iloc[90:].to_numpy(), after.iloc[90:].to_numpy())
