"""Tests for portfolio/backtest_io.py — which baseline columns feed a forecast combination."""

import pandas as pd

from volregime.portfolio.backtest_io import baseline_columns

COLUMNS = ["date", "symbol", "rv_pred", "rv_anchor", "target_rv", "persistence", "har_rv", "har_rv_adj",
           "har_rv_pooled", "har_iv", "har_iv_adj", "garch", "boosting", "deep_ts_lstm"]


def test_all_baselines_are_listed_by_default():
    assert baseline_columns(pd.DataFrame(columns=COLUMNS)) == [
        "persistence", "har_rv", "har_rv_adj", "har_rv_pooled", "har_iv", "har_iv_adj",
        "garch", "boosting", "deep_ts_lstm"]


def test_distinct_drops_the_copies_of_a_forecast():
    """An equal-weight average must not count HAR five times: the re-levelled (_adj) and
    pooled columns are the same forecasts again."""
    assert baseline_columns(pd.DataFrame(columns=COLUMNS), distinct=True) == [
        "persistence", "har_rv", "har_iv", "garch", "boosting", "deep_ts_lstm"]


def test_distinct_changes_nothing_for_v5_files():
    v5 = pd.DataFrame(columns=["date", "symbol", "rv_pred", "target_rv", "persistence", "har_rv",
                               "garch", "boosting", "deep_ts_lstm"])
    assert baseline_columns(v5, distinct=True) == baseline_columns(v5)
