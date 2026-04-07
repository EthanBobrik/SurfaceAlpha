"""Tests for data/targets.py — forward RV, tail indicator, regime label."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.targets import (
    compute_forward_rv,
    compute_tail_indicator,
    compute_regime_label,
    compute_adx,
    compute_atr,
    wilder_smooth,
)


class TestWilderSmooth:
    def test_output_length(self):
        assert len(wilder_smooth(np.ones(30), 5)) == 30

    def test_constant_series_converges(self):
        result = wilder_smooth(np.full(30, 2.0), 5)
        valid = result[~np.isnan(result)]
        assert np.allclose(valid, 2.0, atol=1e-6)

    def test_warmup_is_nan(self):
        result = wilder_smooth(np.ones(30), 5)
        assert np.all(np.isnan(result[:4]))
        assert not np.isnan(result[4])

    def test_too_short_all_nan(self):
        assert np.all(np.isnan(wilder_smooth(np.ones(3), 10)))


class TestComputeATR:
    def _ohlc(self, n=60, seed=1):
        rng = np.random.default_rng(seed)
        close = 100 + np.cumsum(rng.normal(0, 0.5, n))
        high  = close + rng.uniform(0.1, 1.0, n)
        low   = close - rng.uniform(0.1, 1.0, n)
        return high, low, close

    def test_positive_scalar(self):
        h, l, c = self._ohlc()
        assert compute_atr(h, l, c, period=14) > 0

    def test_zero_range_near_zero(self):
        arr = np.ones(50) * 100.0
        assert compute_atr(arr, arr, arr, period=14) >= 0

    def test_wider_bars_larger_atr(self):
        h, l, c = self._ohlc(60, seed=0)
        atr1 = compute_atr(h, l, c, 14)
        atr2 = compute_atr(h * 2, l / 2, c, 14)
        assert atr2 > atr1


class TestComputeADX:
    def _trend(self, n=100):
        close = np.linspace(100, 120, n)
        return close + 1.0, close - 1.0, close

    def test_non_negative(self):
        h, l, c = self._trend()
        assert compute_adx(h, l, c, period=14) >= 0

    def test_strong_trend_above_20(self):
        h, l, c = self._trend(200)
        assert compute_adx(h, l, c, period=14) > 20.0

    def test_too_short_returns_zero(self):
        h, l, c = self._trend(5)
        assert compute_adx(h, l, c, period=14) == 0.0


class TestComputeForwardRV:
    def test_output_types(self):
        rv, log_rv = compute_forward_rv(np.array([0.01, -0.02, 0.015, 0.0, -0.01]), 5)
        assert isinstance(rv, float) and isinstance(log_rv, float)

    def test_rv_formula(self):
        r = np.array([0.01, 0.02, -0.03])
        rv, _ = compute_forward_rv(r, 3)
        assert np.isclose(rv, float(np.sqrt(np.sum(r ** 2))), rtol=1e-6)

    def test_log_rv_equals_log_rv(self):
        r = np.array([0.02, -0.01, 0.015])
        rv, log_rv = compute_forward_rv(r, 3)
        assert np.isclose(log_rv, np.log(rv), rtol=1e-6)

    def test_zero_returns_clipped(self):
        _, log_rv = compute_forward_rv(np.zeros(5), 5)
        assert log_rv == pytest.approx(np.log(1e-10))

    def test_length_mismatch_raises(self):
        with pytest.raises(AssertionError):
            compute_forward_rv(np.zeros(3), 5)


class TestComputeTailIndicator:
    def _hist(self, n=100):
        return np.random.default_rng(0).uniform(0.05, 0.20, n)

    def test_high_rv_is_tail_percentile(self):
        hist = self._hist()
        rv   = float(np.percentile(hist, 95)) + 0.10
        result = compute_tail_indicator(np.zeros(21), rv, "percentile", 90, hist)
        assert result == 1

    def test_low_rv_not_tail_percentile(self):
        hist = self._hist()
        rv   = float(np.percentile(hist, 10))
        result = compute_tail_indicator(np.zeros(21), rv, "percentile", 90, hist)
        assert result == 0

    def test_no_history_returns_zero(self):
        assert compute_tail_indicator(np.ones(5) * 0.1, 0.3, "percentile", 90, None) == 0

    def test_returns_zero_or_one(self):
        hist = self._hist()
        r    = np.random.default_rng(1).normal(0, 0.02, 21)
        rv   = float(np.sqrt(np.sum(r ** 2)))
        assert compute_tail_indicator(r, rv, "percentile", 90, hist) in (0, 1)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown tail method"):
            compute_tail_indicator(np.zeros(5), 0.1, "invalid", 90, None)


class TestComputeRegimeLabel:
    CFG = {
        "ma_period": 200,
        "adx_period": 14,
        "adx_thresholds": {"no_trend": 20},
        "vix_thresholds": {"low": 15, "elevated": 25},
        "atr_short_period": 10,
        "atr_long_period": 50,
        "atr_ratio_thresholds": {"quiet": 0.75, "volatile": 1.25},
    }

    def _window(self, n=250, trend="bull"):
        if trend == "bull":
            close = np.linspace(90, 110, n)
        elif trend == "bear":
            close = np.linspace(110, 90, n)
        else:
            close = np.full(n, 100.0) + np.random.default_rng(0).normal(0, 0.5, n)
        high = close + 1.0
        low  = close - 1.0
        return pd.DataFrame({"adj_close": close, "high": high, "low": low, "close": close})

    def test_returns_0_to_5(self):
        result = compute_regime_label(self._window(), {"vix": 18}, self.CFG)
        assert result in range(6)

    def test_high_vix_volatile(self):
        result = compute_regime_label(self._window(trend="bull"), {"vix": 35}, self.CFG)
        assert result in {1, 3, 5}

    def test_low_vix_quiet(self):
        result = compute_regime_label(self._window(trend="bull"), {"vix": 10}, self.CFG)
        assert result in {0, 2, 4}

    def test_short_window_defaults_sideways(self):
        # Only 50 bars: < ma_period=200, so no trend detected
        result = compute_regime_label(self._window(50, trend="bull"), {"vix": 18}, self.CFG)
        assert result in {4, 5}
