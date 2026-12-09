"""Tests for data/earnings.py — which trading day reacts to an earnings release, and the flags built from those days."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.earnings import EARNINGS_COLUMNS, earnings_flags, reaction_days

CALENDAR = pd.bdate_range("2021-03-01", periods=100)          # Mondays to Fridays, no holidays
MONDAY, TUESDAY, FRIDAY = pd.Timestamp("2021-03-08"), pd.Timestamp("2021-03-09"), pd.Timestamp("2021-03-12")
NEXT_MONDAY = pd.Timestamp("2021-03-15")


def _react(*stamps):
    return list(reaction_days(pd.to_datetime(list(stamps)), CALENDAR))


class TestReactionDays:
    def test_a_release_before_the_open_moves_the_same_day(self):
        assert _react("2021-03-08 07:00") == [MONDAY]

    def test_a_release_during_the_session_moves_the_same_day(self):
        assert _react("2021-03-08 12:30") == [MONDAY]

    def test_a_release_at_or_after_the_close_moves_the_next_trading_day(self):
        assert _react("2021-03-08 16:00") == [TUESDAY]
        assert _react("2021-03-08 17:30") == [TUESDAY]

    def test_a_friday_evening_release_moves_monday(self):
        assert _react("2021-03-12 16:05") == [NEXT_MONDAY]

    def test_a_release_on_a_closed_day_moves_the_next_open_day_whatever_the_hour(self):
        assert _react("2021-03-13 08:00") == [NEXT_MONDAY]
        assert _react("2021-03-13 18:00") == [NEXT_MONDAY]          # not Tuesday: Monday is the first session after it

    def test_releases_outside_the_calendar_are_left_out(self):
        assert _react("2030-01-10 16:00") == []
        assert _react(str(CALENDAR[-1].date()) + " 16:30") == []     # the reaction day would be after the last day
        assert _react("2020-06-01 08:00") == []                      # before the first day: not moved onto it

    def test_days_come_back_sorted_and_once(self):
        out = _react("2021-03-12 07:00", "2021-03-08 17:00", "2021-03-09 08:00", "2021-03-08 07:00")
        assert out == [MONDAY, TUESDAY, FRIDAY]

    def test_no_releases(self):
        assert len(reaction_days(pd.to_datetime([]), CALENDAR)) == 0


class TestEarningsFlags:
    EVENT = CALENDAR[[50]]

    def _flags(self, reactions=None, horizon=21, dates=CALENDAR):
        return earnings_flags(dates, CALENDAR, self.EVENT if reactions is None else reactions, horizon=horizon)

    def test_columns_and_one_row_per_date(self):
        out = self._flags()
        assert list(out.columns) == EARNINGS_COLUMNS == ["earn_next", "earn_past5", "earn_past21"]
        assert len(out) == len(CALENDAR) and set(np.unique(out.to_numpy())) == {0.0, 1.0}

    def test_earn_next_covers_the_days_the_target_covers(self):
        """The 21-day target of day t uses the returns of days t+1 .. t+21."""
        on = np.flatnonzero(self._flags()["earn_next"].to_numpy())
        assert on.min() == 29 and on.max() == 49 and len(on) == 21

    def test_earn_next_follows_the_horizon(self):
        on = np.flatnonzero(self._flags(horizon=5)["earn_next"].to_numpy())
        assert list(on) == [45, 46, 47, 48, 49]

    def test_past_flags_cover_the_days_trailing_vol_covers(self):
        """Trailing 5-day vol on day t uses the returns of days t-4 .. t; trailing 21-day vol those of t-20 .. t."""
        out = self._flags()
        assert list(np.flatnonzero(out["earn_past5"].to_numpy())) == [50, 51, 52, 53, 54]
        on = np.flatnonzero(out["earn_past21"].to_numpy())
        assert on.min() == 50 and on.max() == 70 and len(on) == 21

    def test_the_reaction_day_itself_is_in_the_past_not_the_future(self):
        out = self._flags()
        assert out.loc[50, "earn_next"] == 0 and out.loc[50, "earn_past5"] == 1

    def test_several_events_add_up(self):
        out = self._flags(reactions=CALENDAR[[10, 80]])
        assert out.loc[5, "earn_next"] == 1 and out.loc[70, "earn_next"] == 1 and out.loc[40, "earn_next"] == 0
        assert out.loc[12, "earn_past5"] == 1 and out.loc[82, "earn_past5"] == 1

    def test_no_events_means_no_flags(self):
        assert (self._flags(reactions=CALENDAR[:0]).to_numpy() == 0).all()

    def test_rows_keep_the_order_of_the_dates(self):
        dates = CALENDAR[[60, 30, 50]]
        out = self._flags(dates=dates)
        assert list(out["earn_next"]) == [0, 1, 0] and list(out["earn_past21"]) == [1, 0, 1]

    def test_a_date_outside_the_calendar_is_refused(self):
        with pytest.raises(ValueError, match="calendar"):
            self._flags(dates=pd.to_datetime(["2021-03-06"]))        # a Saturday
