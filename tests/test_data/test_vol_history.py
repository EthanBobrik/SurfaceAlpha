"""Tests for data/vol_history.py."""

import numpy as np
import pandas as pd
import pytest
from datetime import date, timedelta

from volregime.data.vol_history import compute_vol_history_features


def _make_vol_df(n=50, seed=0):
    rng = np.random.default_rng(seed)
    base = date(2022, 1, 3)
    iv_low  = rng.uniform(0.10, 0.15, n)
    iv_high = iv_low + rng.uniform(0.10, 0.20, n)
    iv_cur  = iv_low + rng.uniform(0, 1, n) * (iv_high - iv_low)
    hv_low  = rng.uniform(0.08, 0.12, n)
    hv_high = hv_low + rng.uniform(0.08, 0.18, n)
    hv_cur  = hv_low + rng.uniform(0, 1, n) * (hv_high - hv_low)

    def rnd_dates(n):
        return [(base - timedelta(days=int(d))).isoformat()
                for d in rng.integers(0, 100, n)]

    return pd.DataFrame({
        "date":              [base.isoformat()] * n,
        "act_symbol":        ["SPY"] * n,
        "iv_current":        iv_cur,
        "iv_week_ago":       iv_cur - rng.uniform(-0.02, 0.02, n),
        "iv_month_ago":      iv_cur - rng.uniform(-0.05, 0.05, n),
        "iv_year_high":      iv_high,
        "iv_year_high_date": rnd_dates(n),
        "iv_year_low":       iv_low,
        "iv_year_low_date":  rnd_dates(n),
        "hv_current":        hv_cur,
        "hv_week_ago":       hv_cur - rng.uniform(-0.02, 0.02, n),
        "hv_month_ago":      hv_cur - rng.uniform(-0.05, 0.05, n),
        "hv_year_high":      hv_high,
        "hv_year_high_date": rnd_dates(n),
        "hv_year_low":       hv_low,
        "hv_year_low_date":  rnd_dates(n),
    })


class TestIVRank:
    def test_bounded_zero_to_one(self):
        result = compute_vol_history_features(_make_vol_df())
        valid = result["iv_rank"].dropna()
        assert (valid >= 0.0).all() and (valid <= 1.0).all()

    def test_at_year_high_is_one(self):
        df = _make_vol_df(10)
        df["iv_current"] = df["iv_year_high"]
        valid = compute_vol_history_features(df)["iv_rank"].dropna()
        assert (valid >= 0.99).all()

    def test_at_year_low_is_zero(self):
        df = _make_vol_df(10)
        df["iv_current"] = df["iv_year_low"]
        valid = compute_vol_history_features(df)["iv_rank"].dropna()
        assert (valid <= 0.01).all()

    def test_nan_when_range_zero(self):
        df = _make_vol_df(5)
        df["iv_year_high"] = 0.25
        df["iv_year_low"]  = 0.25
        assert compute_vol_history_features(df)["iv_rank"].isna().all()


class TestHVRank:
    def test_bounded_zero_to_one(self):
        result = compute_vol_history_features(_make_vol_df())
        valid = result["hv_rank"].dropna()
        assert (valid >= 0.0).all() and (valid <= 1.0).all()


class TestVolRiskPremium:
    def test_positive_when_iv_gt_hv(self):
        df = _make_vol_df(10)
        df["iv_current"] = 0.30
        df["hv_current"] = 0.20
        assert (compute_vol_history_features(df)["vol_risk_premium"] > 0).all()

    def test_negative_when_iv_lt_hv(self):
        df = _make_vol_df(10)
        df["iv_current"] = 0.15
        df["hv_current"] = 0.25
        assert (compute_vol_history_features(df)["vol_risk_premium"] < 0).all()


class TestIVMomentum:
    def test_short_positive_direction(self):
        df = _make_vol_df(10)
        df["iv_current"]  = 0.30
        df["iv_week_ago"] = 0.20
        assert (compute_vol_history_features(df)["iv_momentum_short"] > 0).all()

    def test_medium_negative_direction(self):
        df = _make_vol_df(10)
        df["iv_current"]   = 0.25
        df["iv_month_ago"] = 0.35
        assert (compute_vol_history_features(df)["iv_momentum_medium"] < 0).all()


class TestDaysSinceExtremes:
    def test_all_non_negative(self):
        result = compute_vol_history_features(_make_vol_df())
        for col in ["days_since_iv_year_high", "days_since_iv_year_low",
                    "days_since_hv_year_high", "days_since_hv_year_low"]:
            assert (result[col] >= 0).all(), f"{col} has negative values"
