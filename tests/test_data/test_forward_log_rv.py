"""Tests for data/targets.py::forward_log_rv — the target at any horizon, as the sample builder defines it."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.targets import forward_log_rv


def _returns(n=40, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(0.0, 0.01, n), index=pd.bdate_range("2021-01-04", periods=n))


def test_is_the_log_root_sum_of_the_next_h_squared_returns():
    r = _returns()
    out = forward_log_rv(r, 5)
    assert out.iloc[10] == pytest.approx(np.log(np.sqrt((r.iloc[11:16] ** 2).sum())))
    assert out.index.equals(r.index)


def test_the_last_h_days_have_no_target():
    out = forward_log_rv(_returns(), 5)
    assert out.iloc[-5:].isna().all() and out.iloc[:-5].notna().all()


def test_todays_return_and_the_past_play_no_part():
    r = _returns()
    changed = r.copy()
    changed.iloc[:11] = 0.5                       # day 10 and everything before it
    assert forward_log_rv(changed, 5).iloc[10] == pytest.approx(forward_log_rv(r, 5).iloc[10])


def test_a_longer_horizon_sums_more_days():
    r = _returns()
    assert forward_log_rv(r, 21).iloc[3] == pytest.approx(np.log(np.sqrt((r.iloc[4:25] ** 2).sum())))


def test_a_window_of_zero_returns_is_floored_not_minus_infinity():
    r = pd.Series(0.0, index=pd.bdate_range("2021-01-04", periods=12))
    assert forward_log_rv(r, 5).iloc[0] == pytest.approx(np.log(1e-10))
