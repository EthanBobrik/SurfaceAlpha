"""Tests for the per-date implied-vol quality screen (cleaning.pinned_iv_share_by_date)."""

import pandas as pd
import pytest

from volregime.data.cleaning import pinned_iv_share_by_date

SPOT = 100.0


def _quote(date, strike, call_put, mid, iv, delta, dte=30):
    return {"date": pd.Timestamp(date), "strike": strike, "spot": SPOT, "moneyness": strike / SPOT,
            "tau": dte / 365, "call_put": call_put, "bid": mid - 0.05, "ask": mid + 0.05, "iv": iv, "delta": delta}


def test_healthy_day_has_no_pinned_quotes():
    day = "2015-06-01"
    df = pd.DataFrame([_quote(day, 98, "C", 3.6, 0.22, 0.65), _quote(day, 100, "C", 2.4, 0.21, 0.52),
                       _quote(day, 100, "P", 2.3, 0.21, -0.48), _quote(day, 102, "P", 3.5, 0.20, -0.62)])
    assert pinned_iv_share_by_date(df).loc[pd.Timestamp(day)] == 0.0


def test_broken_day_is_flagged():
    # options with obvious time value but an implied vol at the solver floor / a unit delta
    day = "2008-06-02"
    df = pd.DataFrame([_quote(day, 98, "C", 3.6, 0.01488, 1.0), _quote(day, 100, "C", 2.4, 0.01488, 0.98),
                       _quote(day, 100, "P", 2.3, 0.40, -0.48), _quote(day, 102, "P", 3.5, 0.01488, -1.0)])
    assert pinned_iv_share_by_date(df).loc[pd.Timestamp(day)] == pytest.approx(0.75)   # 3 of the 4 quotes


def test_in_the_money_quote_without_time_value_is_not_counted():
    # calm day: a 4%-in-the-money call trading at intrinsic value has no solvable implied vol.
    day = "2017-06-13"
    df = pd.DataFrame([_quote(day, 96, "C", 4.0, 0.01488, 1.0),          # no time value -> ignored
                       _quote(day, 100, "C", 1.2, 0.08, 0.51), _quote(day, 100, "P", 1.1, 0.08, -0.49)])
    assert pinned_iv_share_by_date(df).loc[pd.Timestamp(day)] == 0.0


def test_only_near_the_money_short_dated_quotes_count():
    day = "2008-06-02"
    df = pd.DataFrame([_quote(day, 100, "C", 2.4, 0.21, 0.52),
                       _quote(day, 120, "C", 0.9, 0.01488, 1.0),               # far from the money
                       _quote(day, 100, "C", 9.0, 0.01488, 1.0, dte=400)])     # long dated
    assert pinned_iv_share_by_date(df).loc[pd.Timestamp(day)] == 0.0
