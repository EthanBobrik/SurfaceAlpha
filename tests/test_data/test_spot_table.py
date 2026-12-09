"""
Tests for the unadjusted spot table and the at-the-money sanity check.

Option strikes are never restated after a split or a dividend, so moneyness has
to use the price as it traded on the day. These tests pin that down.
"""

import numpy as np
import pandas as pd
import pytest

from volregime.data.cleaning import (
    atm_moneyness_by_year, check_atm_moneyness, drop_before_valid_from,
)
from volregime.data.underlying import build_spot_table

DATES = pd.bdate_range("2020-08-24", periods=10)
SPLIT_AT = 5                       # 4-for-1 split takes effect on DATES[5]
RAW = np.array([400, 404, 408, 412, 416, 105, 106, 107, 108, 109], dtype=float)


def _yfinance_frame():
    close = RAW.copy()
    close[:SPLIT_AT] /= 4.0        # yfinance 'close' is split-adjusted
    return pd.DataFrame({"date": DATES.date, "symbol": "AAA", "close": close, "adj_close": close * 0.9})


def _write_source(tmp_path, rows=slice(None)):
    coef = np.ones(len(DATES))
    coef[SPLIT_AT] = 4.0
    src = pd.DataFrame({"date": DATES, "close": RAW, "split_coefficient": coef}).iloc[rows]
    src.to_parquet(tmp_path / "aaa.parquet", index=False)


class TestBuildSpotTable:
    def test_uses_unadjusted_source_close(self, tmp_path):
        _write_source(tmp_path)
        spot = build_spot_table(_yfinance_frame(), tmp_path)
        assert np.allclose(spot["spot"].values, RAW)
        assert spot["spot"].dtype == np.float64

    def test_unsplits_yfinance_where_source_has_no_row(self, tmp_path):
        # source knows the split but is missing two pre-split days
        _write_source(tmp_path, rows=[0, 3, 4, 5, 6, 7, 8, 9])
        spot = build_spot_table(_yfinance_frame(), tmp_path)
        assert np.allclose(spot["spot"].values, RAW)

    def test_falls_back_to_yfinance_close_without_source(self, tmp_path):
        spot = build_spot_table(_yfinance_frame(), tmp_path)   # no file written
        assert np.allclose(spot["spot"].values, _yfinance_frame()["close"].values)

    def test_never_uses_dividend_adjusted_close(self, tmp_path):
        _write_source(tmp_path)
        spot = build_spot_table(_yfinance_frame(), tmp_path)
        assert not np.allclose(spot["spot"].values, _yfinance_frame()["adj_close"].values)


def _chain(spot_scale=1.0, n=400):
    """50-delta options struck at the true price; 'spot' may be mis-scaled."""
    rng = np.random.default_rng(0)
    strike = rng.uniform(95, 105, n)
    df = pd.DataFrame({
        "date": pd.Timestamp("2019-06-03").date(), "act_symbol": "AAA",
        "strike": strike, "delta": rng.choice([0.5, -0.5], n), "tau": 30 / 365,
    })
    df["moneyness"] = df["strike"] / (100.0 * spot_scale)
    return df


class TestAtmCheck:
    def test_aligned_spot_passes(self):
        table = atm_moneyness_by_year(_chain())
        assert np.isclose(table["atm_moneyness"].iloc[0], 1.0, atol=0.02)
        check_atm_moneyness(table)

    def test_dividend_adjusted_spot_fails(self):
        with pytest.raises(ValueError, match="Spot price does not match"):
            check_atm_moneyness(atm_moneyness_by_year(_chain(spot_scale=0.83)))   # SPY in 2015

    def test_split_adjusted_spot_fails(self):
        with pytest.raises(ValueError):
            check_atm_moneyness(atm_moneyness_by_year(_chain(spot_scale=0.25)))   # AAPL before Aug 2020

    def test_thin_groups_are_ignored(self):
        check_atm_moneyness(atm_moneyness_by_year(_chain(spot_scale=0.25, n=50)))


class TestDropBeforeValidFrom:
    def test_drops_only_the_named_symbol_before_its_date(self):
        df = pd.DataFrame({
            "date": [pd.Timestamp(d).date() for d in ("2021-09-01", "2022-06-09", "2021-09-01")],
            "act_symbol": ["META", "META", "SPY"],
        })
        out = drop_before_valid_from(df, {"META": "2022-06-09"})
        assert list(zip(out["act_symbol"], map(str, out["date"]))) == \
               [("META", "2022-06-09"), ("SPY", "2021-09-01")]

    def test_no_config_is_a_no_op(self):
        df = pd.DataFrame({"date": [pd.Timestamp("2021-09-01").date()], "act_symbol": ["META"]})
        assert len(drop_before_valid_from(df, None)) == 1
