"""
Tests for portfolio/regime_rules.py and portfolio/overlay.py.
"""

import numpy as np
import pytest

from volregime.portfolio.regime_rules import (
    RegimeRules,
    REGIME_INT_TO_NAME,
    REGIME_NAME_TO_INT,
    compute_atr,
    compute_adx,
    _wilder_smooth,
    identify_regime,
)
from volregime.portfolio.overlay import PortfolioOverlay


class TestRegimeMaps:
    def test_six_regimes(self):
        assert len(REGIME_INT_TO_NAME) == 6

    def test_inverse_consistency(self):
        for k, v in REGIME_INT_TO_NAME.items():
            assert REGIME_NAME_TO_INT[v] == k

    def test_known_names(self):
        assert REGIME_INT_TO_NAME[0] == "bull_quiet"
        assert REGIME_INT_TO_NAME[3] == "bear_volatile"
        assert REGIME_INT_TO_NAME[5] == "sideways_volatile"


def _trend(n=200, d=1):
    close = 100.0 + d * np.linspace(0, 30, n)
    return close + 1.5, close - 1.5, close


class TestWilderSmooth:
    def test_output_length(self):
        assert len(_wilder_smooth(np.ones(50), 10)) == 50

    def test_constant_converges(self):
        result = _wilder_smooth(np.full(50, 3.0), 10)
        assert np.allclose(result[9:], 3.0, atol=1e-4)

    def test_too_short_returns_zeros(self):
        assert np.all(_wilder_smooth(np.ones(3), 10) == 0.0)


class TestComputeATR:
    def test_non_negative(self):
        h, l, c = _trend()
        assert np.all(compute_atr(h, l, c, 14) >= 0.0)

    def test_shape(self):
        h, l, c = _trend(100)
        assert len(compute_atr(h, l, c, 14)) == 100

    def test_wider_bars_larger_atr(self):
        h, l, c = _trend()
        assert compute_atr(h * 1.5, l / 1.5, c, 14)[-1] > compute_atr(h, l, c, 14)[-1]


class TestComputeADX:
    def test_non_negative(self):
        h, l, c = _trend()
        assert np.all(compute_adx(h, l, c, 14) >= 0.0)

    def test_shape(self):
        h, l, c = _trend(150)
        assert len(compute_adx(h, l, c, 14)) == 150

    def test_strong_trend_above_20(self):
        h, l, c = _trend(300)
        assert compute_adx(h, l, c, 14)[-1] > 20.0


REGIME_CFG = {
    "backtest": {
        "regime_identification": {
            "ma_period": 200, "adx_period": 14,
            "adx_thresholds": {"no_trend": 20},
            "atr_short_period": 10, "atr_long_period": 50,
            "atr_ratio_thresholds": {"quiet": 0.75, "volatile": 1.25},
            "vix_thresholds": {"extreme": 30},
        }
    }
}


class TestIdentifyRegime:
    def test_returns_int_and_signals(self):
        h, l, c = _trend(300)
        label, signals = identify_regime(h, l, c, REGIME_CFG)
        assert isinstance(label, int) and 0 <= label <= 5
        assert isinstance(signals, dict)

    def test_signals_keys(self):
        h, l, c = _trend(300)
        _, signals = identify_regime(h, l, c, REGIME_CFG)
        required = {"regime_label", "regime_name", "above_200ma", "adx_14",
                    "atr_ratio", "is_sideways", "is_volatile", "is_quiet"}
        assert required <= set(signals)

    def test_high_vix_forces_volatile(self):
        h, l, c = _trend(300)
        label, _ = identify_regime(h, l, c, REGIME_CFG, vix=np.full(300, 35.0))
        assert label in {1, 3, 5}

    def test_regime_name_matches_int(self):
        h, l, c = _trend(300)
        label, signals = identify_regime(h, l, c, REGIME_CFG)
        assert REGIME_INT_TO_NAME[label] == signals["regime_name"]

    def test_bull_trend_above_200ma(self):
        h, l, c = _trend(300, d=1)
        _, signals = identify_regime(h, l, c, REGIME_CFG, vix=np.full(300, 12.0))
        assert signals["above_200ma"] is True


class TestRegimeRules:
    @pytest.fixture
    def rules(self):
        return RegimeRules({})

    def test_default_position_sizes(self, rules):
        assert rules.get_position_size("bull_quiet")        == pytest.approx(1.0)
        assert rules.get_position_size("sideways_volatile") == pytest.approx(0.0)
        assert rules.get_position_size("bear_volatile")     == pytest.approx(0.375)

    def test_unknown_regime_returns_half(self, rules):
        assert rules.get_position_size("unknown_regime") == pytest.approx(0.5)

    def test_adx_override_below_threshold(self, rules):
        size, applied = rules.apply_adx_override(1.0, adx_14=10.0)
        assert applied is True
        assert size == pytest.approx(1.0 * (1.0 - rules.size_reduction))

    def test_adx_override_above_threshold(self, rules):
        size, applied = rules.apply_adx_override(1.0, adx_14=30.0)
        assert applied is False
        assert size == pytest.approx(1.0)

    def test_crisis_regimes(self, rules):
        assert rules.is_crisis_regime("bear_volatile")     is True
        assert rules.is_crisis_regime("sideways_volatile") is True
        assert rules.is_crisis_regime("bull_quiet")        is False

    def test_custom_config_overrides(self):
        cfg = {
            "backtest": {
                "regime_rules": {
                    "bull_quiet": {"position_size": 0.8, "atr_stop_multiplier": 1.5}
                },
                "adx_override": {"enabled": True, "adx_threshold": 25, "size_reduction": 0.3},
            }
        }
        rules = RegimeRules(cfg)
        assert rules.get_position_size("bull_quiet") == pytest.approx(0.8)
        assert rules.adx_threshold                   == pytest.approx(25.0)
        assert rules.size_reduction                  == pytest.approx(0.3)


class TestPortfolioOverlay:
    @pytest.fixture
    def overlay(self):
        return PortfolioOverlay({})

    def test_transaction_cost_proportional(self, overlay):
        assert overlay.transaction_cost(0.5, 1.0) > overlay.transaction_cost(0.5, 0.6)

    def test_transaction_cost_zero_no_change(self, overlay):
        assert overlay.transaction_cost(0.8, 0.8) == pytest.approx(0.0)

    def test_should_rebalance_above_threshold(self, overlay):
        overlay.min_trade_threshold = 0.02
        assert overlay.should_rebalance(0.5, 0.53) is True

    def test_should_rebalance_below_threshold(self, overlay):
        overlay.min_trade_threshold = 0.02
        assert overlay.should_rebalance(0.5, 0.505) is False

    def test_cost_bps_positive(self, overlay):
        assert overlay.cost_bps > 0.0

    def test_defaults_w_max_w_min(self, overlay):
        assert overlay.w_max == pytest.approx(1.5)
        assert overlay.w_min == pytest.approx(0.0)

    def test_overlay_compute_pipeline(self, overlay):
        probs   = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
        result  = overlay.compute(log_rv_pred=-2.0, regime_probs=probs)
        assert "weight" in result
        assert 0.0 <= result["weight"] <= 1.5

    def test_overlay_compute_batch(self, overlay):
        probs   = np.tile(np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1]), (5, 1))
        results = overlay.compute_batch(np.full(5, -2.0), probs)
        assert len(results) == 5
