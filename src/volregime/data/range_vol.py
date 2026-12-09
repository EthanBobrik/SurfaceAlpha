"""
Volatility from each day's open, high, low and close.

A squared close-to-close return is a very noisy reading of one day's variance. The
day's range holds more information: Garman and Klass (1980) estimate the variance
between the open and the close from the high, the low and the close, about seven
times more efficiently than the squared return does. Adding the squared overnight
return (previous close to open) gives a full-day variance that can stand next to the
close-to-close terms of a HAR regression.

Every quantity is a ratio of prices inside one day or across one night, so a split
adjustment (all prices divided by the same number) changes nothing.

    intraday  = 0.5 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2
    overnight = ln(O_t / C_{t-1})^2
    features  = log sqrt(horizon * mean of (intraday + overnight) over 5 / 21 / 63 days)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_WINDOWS = (5, 21, 63)
RANGE_VOL_COLUMNS = [f"log_rng{w}" for w in _WINDOWS]


def garman_klass_variance(bars: pd.DataFrame) -> pd.Series:
    """Open-to-close variance of each day. `bars` has open, high, low, close columns."""
    high_low = np.log(bars["high"] / bars["low"])
    close_open = np.log(bars["close"] / bars["open"])
    return 0.5 * high_low ** 2 - (2.0 * np.log(2.0) - 1.0) * close_open ** 2


def daily_range_variance(bars: pd.DataFrame) -> pd.Series:
    """Full-day variance: the squared overnight return plus the Garman-Klass intraday variance."""
    overnight = np.log(bars["open"] / bars["close"].shift(1))
    return overnight ** 2 + garman_klass_variance(bars)


def range_vol_features(bars: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """
    Trailing range-based vol terms, using bars up to and including each date.

    Same units as data/surface_factors.trailing_rv_features: log of the vol over
    `horizon` days. A window with a missing day is missing.

    Args:
        bars: one row per trading day in date order, with open, high, low, close

    Returns:
        DataFrame with RANGE_VOL_COLUMNS, same index as the input
    """
    variance = daily_range_variance(bars)
    out = pd.DataFrame(index=bars.index)
    for window in _WINDOWS:
        out[f"log_rng{window}"] = np.log(np.sqrt(horizon * variance.rolling(window).mean()).clip(lower=1e-6))
    return out
