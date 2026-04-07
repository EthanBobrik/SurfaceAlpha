"""Tests for data/cleaning.py."""

import pandas as pd
import numpy as np
import pytest
from datetime import date, timedelta

from volregime.data.cleaning import (
    standardize_call_put,
    rename_iv_column,
    filter_quality,
    filter_maturity,
    filter_moneyness,
    detect_obs_frequency,
    detect_gaps,
)

def _make_option_df(n=10, call_put="C"):
    rng = np.random.default_rng(0)
    bid = rng.uniform(5.0, 10.0, n)
    ask = bid + rng.uniform(0.1, 0.5, n)
    return pd.DataFrame({
        "call_put":  [call_put] * n,
        "bid":       bid,
        "ask":       ask,
        "iv":        rng.uniform(0.10, 0.80, n),
        "delta":     rng.uniform(0.20, 0.70, n),
        "vega":      rng.uniform(0.01, 0.10, n),
        "tau":       rng.uniform(0.05, 1.0, n),
        "moneyness": rng.uniform(0.85, 1.15, n),
    })

FILTERS = {
    "min_bid": 0.1, "max_spread_pct": 0.95,
    "min_iv": 0.01, "max_iv": 5.0,
    "min_delta_abs": 0.05, "max_delta_abs": 0.95,
}

class TestStandardizeCallPut:
    def test_call_full_word(self):
        df = pd.DataFrame({"call_put": ["CALL", "call", "Call"]})
        assert (standardize_call_put(df)["call_put"] == "C").all()

    def test_put_full_word(self):
        df = pd.DataFrame({"call_put": ["PUT", "put", "Put"]})
        assert (standardize_call_put(df)["call_put"] == "P").all()

    def test_already_normalized(self):
        df = pd.DataFrame({"call_put": ["C", "P", "C"]})
        assert list(standardize_call_put(df)["call_put"]) == ["C", "P", "C"]

    def test_strips_whitespace(self):
        df = pd.DataFrame({"call_put": [" CALL ", " put "]})
        assert list(standardize_call_put(df)["call_put"]) == ["C", "P"]

    def test_does_not_mutate_original(self):
        df = pd.DataFrame({"call_put": ["CALL", "PUT"]})
        _ = standardize_call_put(df)
        assert list(df["call_put"]) == ["CALL", "PUT"]

class TestRenameIVColumn:
    def test_renames_vol_to_iv(self):
        df = pd.DataFrame({"vol": [0.2, 0.3], "bid": [1.0, 2.0]})
        result = rename_iv_column(df)
        assert "iv" in result.columns and "vol" not in result.columns

    def test_no_rename_if_iv_exists(self):
        df = pd.DataFrame({"iv": [0.2], "vol": [0.3]})
        result = rename_iv_column(df)
        assert "iv" in result.columns and "vol" in result.columns

    def test_no_rename_if_neither(self):
        df = pd.DataFrame({"bid": [1.0]})
        assert "iv" not in rename_iv_column(df).columns

class TestFilterQuality:
    def test_all_pass_wide_filters(self):
        df = _make_option_df(20)
        assert len(filter_quality(df, FILTERS)) == 20

    def test_removes_low_bid(self):
        df = _make_option_df(5)
        df.loc[0, "bid"] = 0.0
        assert len(filter_quality(df, FILTERS)) < 5

    def test_removes_high_iv(self):
        df = _make_option_df(5)
        df.loc[0, "iv"] = 10.0
        assert 0 not in filter_quality(df, {**FILTERS, "max_iv": 2.0}).index

    def test_removes_ask_lt_bid(self):
        df = _make_option_df(5)
        df.loc[0, "ask"] = df.loc[0, "bid"] - 0.01
        assert 0 not in filter_quality(df, FILTERS).index

    def test_removes_delta_out_of_range(self):
        df = _make_option_df(5)
        df.loc[0, "delta"] = 0.01
        assert 0 not in filter_quality(df, FILTERS).index

    def test_empty_df_returns_empty(self):
        assert len(filter_quality(_make_option_df(0), FILTERS)) == 0

class TestFilterMaturity:
    def test_inside_range_kept(self):
        df = pd.DataFrame({"tau": [30/365, 60/365, 90/365]})
        assert len(filter_maturity(df, min_days=7, max_days=180)) == 3

    def test_outside_range_removed(self):
        df = pd.DataFrame({"tau": [2/365, 400/365]})
        assert len(filter_maturity(df, min_days=7, max_days=365)) == 0

    def test_boundary_included(self):
        df = pd.DataFrame({"tau": [7/365, 180/365]})
        assert len(filter_maturity(df, min_days=7, max_days=180)) == 2

class TestFilterMoneyness:
    def test_keeps_atm(self):
        df = pd.DataFrame({"moneyness": [0.95, 1.00, 1.05]})
        assert len(filter_moneyness(df, 0.80, 1.20)) == 3

    def test_removes_deep_otm(self):
        df = pd.DataFrame({"moneyness": [0.50, 1.00, 1.60]})
        assert len(filter_moneyness(df, 0.80, 1.20)) == 1

class TestDetectObsFrequency:
    def _dates(self, n, step):
        d = date(2022, 1, 3)
        out = []
        for _ in range(n):
            out.append(d)
            d += timedelta(days=step)
        return pd.Series(out)

    def test_daily(self):
        assert detect_obs_frequency(self._dates(30, 1)) == "daily"

    def test_weekly(self):
        assert detect_obs_frequency(self._dates(20, 7)) == "weekly"

    def test_single_unknown(self):
        assert detect_obs_frequency(pd.Series([date(2022, 1, 3)])) == "unknown"

class TestDetectGaps:
    def _cal(self, n):
        start = date(2022, 1, 3)
        return [start + timedelta(days=i) for i in range(n)]

    def test_all_present_all_keep(self):
        cal = self._cal(5)
        result = detect_gaps(set(cal), cal, max_gap_days=5, policy="forward_fill")
        assert all(r["action"] == "keep" for r in result)

    def test_missing_within_gap_filled(self):
        cal = self._cal(5)
        present = {cal[0], cal[3], cal[4]}
        result = detect_gaps(present, cal, max_gap_days=5, policy="forward_fill")
        actions = {r["date"]: r["action"] for r in result}
        assert actions[cal[1]] == "fill"
        assert actions[cal[2]] == "fill"

    def test_gap_too_long_dropped(self):
        cal = self._cal(10)
        present = {cal[0], cal[9]}
        result = detect_gaps(present, cal, max_gap_days=3, policy="forward_fill")
        assert any(r["action"] == "drop" for r in result)

    def test_skip_policy_never_fills(self):
        cal = self._cal(5)
        present = {cal[0], cal[4]}
        result = detect_gaps(present, cal, max_gap_days=10, policy="skip")
        assert "fill" not in [r["action"] for r in result]
