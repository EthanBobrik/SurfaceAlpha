"""Tests for baselines/online_correction.py — a level correction learned from errors that have already matured."""

import numpy as np
import pandas as pd
import pytest

from volregime.baselines.online_correction import online_level_correction

H = 21


def _days(n):
    return pd.bdate_range("2020-01-01", periods=n).to_numpy()


def _run(error, kind="bias", halflife=None, **kwargs):
    """One row per day, a forecast of 0 and the given error (target - forecast)."""
    error = np.asarray(error, dtype="float64")
    return online_level_correction(_days(len(error)), np.zeros(len(error)), error,
                                   horizon=H, halflife=halflife, kind=kind, **kwargs)


class TestMaturity:
    def test_no_correction_until_an_error_has_matured(self):
        out = _run(np.full(60, 0.3))
        assert (out[:H] == 0).all() and (out[H:] != 0).all()

    def test_a_step_in_the_error_is_seen_only_after_the_horizon(self):
        """The target of day k is known on day k + horizon, not a day earlier."""
        k = 40
        error = np.where(np.arange(100) >= k, 1.0, 0.0)
        out = _run(error, halflife=10)
        assert (out[:k + H] == 0).all()
        assert out[k + H] > 0

    def test_a_later_target_does_not_change_an_earlier_correction(self):
        rng = np.random.default_rng(0)
        error = rng.normal(0, 0.3, 150)
        changed = error.copy()
        changed[80:] += 2.0
        for kind in ("bias", "qlike"):
            a, b = _run(error, kind=kind, halflife=30), _run(changed, kind=kind, halflife=30)
            np.testing.assert_array_equal(a[:80 + H], b[:80 + H])
            assert not np.allclose(a[80 + H:], b[80 + H:])

    def test_a_day_without_rows_still_counts_as_time(self):
        """With the trading calendar given, maturity is counted in trading days, not in days that have rows."""
        calendar = _days(30)
        dates = calendar[[0, 25]]
        seen = online_level_correction(dates, np.zeros(2), np.array([0.4, 0.0]), horizon=H, kind="bias",
                                       calendar=calendar)
        assert seen[1] == pytest.approx(0.4)            # 25 trading days later: the first error is known
        unseen = online_level_correction(dates, np.zeros(2), np.array([0.4, 0.0]), horizon=H, kind="bias")
        assert unseen[1] == 0                            # without a calendar the two rows are 1 step apart

    def test_a_date_outside_the_calendar_is_refused(self):
        with pytest.raises(ValueError, match="calendar"):
            online_level_correction(_days(5), np.zeros(5), np.zeros(5), horizon=H, calendar=_days(3))


class TestLevel:
    def test_a_constant_log_error_is_recovered_by_both_kinds(self):
        for kind in ("bias", "qlike"):
            assert _run(np.full(80, 0.1), kind=kind)[-1] == pytest.approx(0.1)

    def test_bias_is_the_mean_log_error(self):
        rng = np.random.default_rng(1)
        error = rng.normal(0.05, 0.4, 200)
        assert _run(error, kind="bias")[-1] == pytest.approx(error[:200 - H].mean())

    def test_qlike_is_the_shift_that_makes_the_variance_forecast_unbiased(self):
        from volregime.baselines.har_rv import qlike_level_shift
        rng = np.random.default_rng(2)
        error = rng.normal(0.0, 0.4, 200)
        matured = error[:200 - H]
        assert _run(error, kind="qlike")[-1] == pytest.approx(qlike_level_shift(np.zeros(len(matured)), matured))
        assert _run(error, kind="qlike")[-1] > _run(error, kind="bias")[-1]      # Jensen: spikes weigh more

    def test_an_unknown_kind_is_refused(self):
        with pytest.raises(ValueError, match="kind"):
            _run(np.zeros(30), kind="median")


class TestWeights:
    def test_without_a_halflife_every_matured_day_weighs_the_same(self):
        error = np.r_[np.zeros(50), np.ones(50), np.zeros(H)]
        assert _run(error)[-1] == pytest.approx(0.5)

    def test_halflife_is_counted_in_days(self):
        """A new level is half-absorbed after `halflife` matured days (exactly: (1 - 0.5) / (1 - 0.5^(N/h)))."""
        halflife, n_old = 20, 400
        error = np.r_[np.zeros(n_old), np.ones(halflife), np.zeros(H)]
        expected = (1 - 0.5) / (1 - 0.5 ** ((n_old + halflife) / halflife))
        assert _run(error, halflife=halflife)[-1] == pytest.approx(expected)

    def test_a_shorter_halflife_follows_a_change_faster(self):
        error = np.r_[np.zeros(200), np.ones(30), np.zeros(H)]
        assert _run(error, halflife=10)[-1] > _run(error, halflife=100)[-1]

    def test_days_weigh_equally_whatever_their_row_count(self):
        days = _days(60)
        dates = np.r_[np.repeat(days[0], 9), days[1], days[59]]          # 9 rows on day 0, 1 row on day 1
        target = np.r_[np.full(9, 1.0), 0.0, 0.0]
        out = online_level_correction(dates, np.zeros(11), target, horizon=H, kind="bias", calendar=days)
        assert out[-1] == pytest.approx(0.5)

    def test_rows_of_a_day_share_one_correction(self):
        days = _days(50)
        dates = np.repeat(days, 3)
        rng = np.random.default_rng(3)
        out = online_level_correction(dates, np.zeros(150), rng.normal(0, 0.3, 150), horizon=H, halflife=15)
        assert np.allclose(out.reshape(50, 3), out.reshape(50, 3)[:, :1])

    def test_rows_without_a_target_are_ignored(self):
        error = np.full(80, 0.2)
        holes = error.copy()
        holes[10:20] = np.nan
        assert _run(holes)[-1] == pytest.approx(0.2)
        np.testing.assert_array_equal(np.isfinite(_run(holes)), np.ones(80, dtype=bool))

    def test_row_order_does_not_matter(self):
        rng = np.random.default_rng(4)
        days, error = _days(120), rng.normal(0, 0.3, 120)
        order = rng.permutation(120)
        straight = online_level_correction(days, np.zeros(120), error, horizon=H, halflife=25, kind="qlike")
        shuffled = online_level_correction(days[order], np.zeros(120), error[order], horizon=H, halflife=25, kind="qlike")
        np.testing.assert_allclose(shuffled, straight[order])
