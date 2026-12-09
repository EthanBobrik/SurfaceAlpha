"""
Earnings announcements as model inputs.

A company's results move its stock on one day a quarter, by several times an
ordinary day's move. Whether that day falls inside the 21 days being forecast is
known in advance (the calendar is public), and price history alone cannot know it.

    reaction day  the first session whose close-to-close return can contain the news:
                  the release day itself for a release before the close, the next
                  session for a release at or after it

    earn_next     1 if a reaction day falls in the next `horizon` sessions (the days the target covers)
    earn_past5    1 if one fell in the last 5 sessions, today included (the days trailing 5-day vol covers)
    earn_past21   the same for the last 21 sessions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EARNINGS_COLUMNS = ["earn_next", "earn_past5", "earn_past21"]
_PAST_WINDOWS = (5, 21)


def reaction_days(announced, calendar, close_hour: int = 16) -> pd.DatetimeIndex:
    """
    The sessions that react to each release, sorted, each once.

    Args:
        announced:  release times in the exchange's local time (no timezone)
        calendar:   trading days in date order
        close_hour: a release at or after this hour on a session moves the next session

    A release on a closed day moves the next session whatever its hour. Releases dated
    before the first calendar day, or whose reaction day is after the last, are left out.
    """
    announced = pd.DatetimeIndex(announced)
    calendar = pd.DatetimeIndex(calendar)
    if len(announced) == 0 or len(calendar) == 0:
        return calendar[:0]
    day = announced.normalize()
    position = calendar.searchsorted(day, side="left")              # first session on or after the release date
    inside = np.asarray(day >= calendar[0]) & (position < len(calendar))
    on_session = np.zeros(len(day), dtype=bool)
    on_session[inside] = calendar[position[inside]] == day[inside]
    position = position + (on_session & np.asarray(announced.hour >= close_hour))
    return calendar[np.unique(position[inside & (position < len(calendar))])]


def earnings_flags(dates, calendar, reactions, horizon: int = 21) -> pd.DataFrame:
    """
    EARNINGS_COLUMNS for each date, as 0/1 floats, in the order of `dates`.

    Args:
        dates:     forecast days; each must be a calendar day
        calendar:  trading days in date order
        reactions: reaction days (from reaction_days); each must be a calendar day
        horizon:   length of the forecast window in sessions
    """
    dates, calendar, reactions = pd.DatetimeIndex(dates), pd.DatetimeIndex(calendar), pd.DatetimeIndex(reactions)
    n = len(calendar)

    def positions(days: pd.DatetimeIndex) -> np.ndarray:
        found = calendar.searchsorted(days)
        if (found >= n).any() or (calendar[np.minimum(found, n - 1)] != days).any():
            raise ValueError("Every date and reaction day must be in the calendar.")
        return found

    today = positions(dates)
    is_event = np.zeros(n)
    is_event[positions(reactions)] = 1.0
    before = np.r_[0.0, np.cumsum(is_event)]                        # before[k] = events on sessions 0 .. k-1

    def events_between(first: np.ndarray, last: np.ndarray) -> np.ndarray:
        """Number of events on sessions first .. last (inclusive), clipped to the calendar."""
        return before[np.clip(last + 1, 0, n)] - before[np.clip(first, 0, n)]

    out = {"earn_next": events_between(today + 1, today + horizon) > 0}
    for window in _PAST_WINDOWS:
        out[f"earn_past{window}"] = events_between(today - window + 1, today) > 0
    return pd.DataFrame(out, columns=EARNINGS_COLUMNS).astype("float64")
