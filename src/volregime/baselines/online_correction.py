"""
A level correction that follows the forecast's own recent errors.

The V6 anchor adds one constant per fold to the HAR forecast (har_rv.qlike_level_shift,
fitted on the training fold). That constant is right on average and wrong most of the
time: too small inside a crisis, too large in a calm year. This module replaces it with
a running estimate that uses ONLY errors already known on the forecast date.

A forecast made on day t for the next `horizon` days is scored on day t + horizon. So
on day t the errors of the forecasts made on or before day t - horizon are known, and
nothing later is. The correction for day t is a weighted average over those days, each
day counting once (the mean over its rows) and old days fading with a half-life:

    kind="bias"    c_t = average of (target - forecast)                 (mean log error)
    kind="qlike"   c_t = 0.5 * log(average of exp(2 (target - forecast)))
                   the shift that makes the VARIANCE forecast unbiased, which is what
                   QLIKE rewards; with no half-life it is qlike_level_shift on the matured days

The corrected forecast is `forecast + c_t`.
"""

from __future__ import annotations

import numpy as np

_STATISTICS = {
    "bias": (lambda error: error, lambda mean: mean),
    "qlike": (lambda error: np.exp(2.0 * error), lambda mean: 0.5 * np.log(mean)),
}


def online_level_correction(
    dates: np.ndarray,
    forecast: np.ndarray,
    target: np.ndarray,
    horizon: int,
    halflife: float | None = None,
    kind: str = "qlike",
    calendar: np.ndarray | None = None,
) -> np.ndarray:
    """
    The amount to add to each row's log-vol forecast, from errors that had matured by the row's date.

    Args:
        dates:    (N,) forecast date of each row, in any order
        forecast: (N,) log-vol forecasts
        target:   (N,) realised log vol; NaN where it is not known (those rows teach nothing)
        horizon:  days until a forecast can be scored
        halflife: days after which a matured error counts half; None = every matured day counts the same
        kind:     "bias" or "qlike" (see the module text)
        calendar: sorted trading days used to count time. Default: the days that have rows,
                  which can only make the wait longer than `horizon` trading days, never shorter.

    Returns:
        (N,) corrections; 0 where no error has matured yet
    """
    if kind not in _STATISTICS:
        raise ValueError(f"Unknown kind {kind!r}: use 'bias' or 'qlike'.")
    statistic, to_shift = _STATISTICS[kind]

    dates = np.asarray(dates, dtype="datetime64[ns]")
    calendar = np.unique(dates) if calendar is None else np.asarray(calendar, dtype="datetime64[ns]")
    day = np.searchsorted(calendar, dates)
    if (day >= len(calendar)).any() or (calendar[np.minimum(day, len(calendar) - 1)] != dates).any():
        raise ValueError("Every row's date must be in the calendar.")

    # one value per calendar day: the mean statistic over the day's rows with a known target
    error = np.asarray(target, dtype="float64") - np.asarray(forecast, dtype="float64")
    known = np.isfinite(error)
    n_rows = np.bincount(day[known], minlength=len(calendar)).astype("float64")
    total = np.bincount(day[known], weights=statistic(error[known]), minlength=len(calendar))
    has_rows = n_rows > 0
    day_mean = np.divide(total, n_rows, out=np.zeros_like(total), where=has_rows)

    # weighted sums over the days up to and including each day, old days fading by `decay` per day
    decay = 1.0 if halflife is None else 0.5 ** (1.0 / float(halflife))
    weighted_sum = np.zeros(len(calendar))
    weight = np.zeros(len(calendar))
    s = w = 0.0
    for i in range(len(calendar)):
        s = decay * s + day_mean[i]
        w = decay * w + has_rows[i]
        weighted_sum[i], weight[i] = s, w

    # a row on day i may use the days up to i - horizon
    matured = day - horizon
    usable = matured >= 0
    s_row = np.where(usable, weighted_sum[np.maximum(matured, 0)], 0.0)
    w_row = np.where(usable, weight[np.maximum(matured, 0)], 0.0)
    out = np.zeros(len(dates))
    seen = w_row > 0
    out[seen] = to_shift(s_row[seen] / w_row[seen])
    return out
