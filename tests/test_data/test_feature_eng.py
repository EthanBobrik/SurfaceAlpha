"""Tests for data/feature_eng.py."""

import pytest


class TestMarketStateFeatureNames:
    """The names must follow the same switches, in the same order, as the vector itself."""

    CONFIGS = [
        {},                                                              # defaults: vix + spy_return
        {"vix": True, "spy_return": True, "risk_free_rate": True},       # V4
        {"vix": True, "spy_return": True, "risk_free_rate": True, "spy_pct_from_ma200": True,
         "spy_adx14": True, "spy_atr_ratio": True},                      # V5
        {"vix": True, "spy_return": True, "risk_free_rate": False, "spy_pct_from_ma200": True,
         "spy_adx14": True, "spy_atr_ratio": True},                      # V6
        {"vix": False, "spy_return": True, "spy_atr_ratio": True},
    ]

    def test_v6_names(self):
        from volregime.data.feature_eng import market_state_feature_names
        assert market_state_feature_names(self.CONFIGS[3]) == [
            "vix", "spy_return", "spy_pct_from_ma200", "spy_adx14", "spy_atr_ratio"]

    def test_one_name_per_value_of_the_vector(self):
        import pandas as pd
        from volregime.data.feature_eng import build_market_state_vector, market_state_feature_names
        row = pd.Series({"vix": 20.0, "spy_return": 0.01, "risk_free_rate": 0.02, "spy_pct_from_ma200": 0.03,
                         "spy_adx14": 40.0, "spy_atr_ratio": 1.1})
        for cfg in self.CONFIGS:
            assert len(market_state_feature_names(cfg)) == len(build_market_state_vector(row, cfg)), cfg

    def test_names_line_up_with_the_values(self):
        import pandas as pd
        from volregime.data.feature_eng import build_market_state_vector, market_state_feature_names
        row = pd.Series({"vix": 20.0, "spy_return": 0.01, "risk_free_rate": 0.02, "spy_pct_from_ma200": 0.03,
                         "spy_adx14": 40.0, "spy_atr_ratio": 1.1})
        cfg = self.CONFIGS[3]
        values = dict(zip(market_state_feature_names(cfg), build_market_state_vector(row, cfg)))
        assert values["vix"] == 20.0 and values["spy_atr_ratio"] == pytest.approx(1.1)
        assert values["spy_adx14"] == pytest.approx(0.40)      # stored as a 0-1 fraction
