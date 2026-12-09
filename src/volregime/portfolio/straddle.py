"""
An at-the-money straddle, and what it pays when it is delta-hedged to expiry.

A straddle is a call and a put on the same strike and expiry. Bought and hedged
every day, it makes money when the stock moves more than the option price implied
and loses when it moves less, whichever way the stock goes. That makes it the
direct way to trade a volatility forecast against implied volatility.

Everything here is Black-Scholes with no interest and no dividends:

    value = S (2 N(d1) - 1) - K (2 N(d2) - 1)     d1 = (ln(S/K) + sigma^2 tau / 2) / (sigma sqrt(tau))
    delta = 2 N(d1) - 1                           d2 = d1 - sigma sqrt(tau)
    vega  = 2 S n(d1) sqrt(tau)                   (per 1.00 of vol)

The hedge uses the delta at the vol implied on the entry day, for the whole life
of the trade. That needs one option quote (the entry) and the stock's daily closes,
nothing else. On average the hedge earns nothing, so a long straddle earns its
value at the vol that is realised minus the price paid: at the money, about vega
times (realised vol - implied vol).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

DAYS_PER_YEAR = 252.0
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _terms(spot, strike, sigma, tau):
    """Broadcast inputs, and d1 / total vol where there is time and vol left (`live`)."""
    spot, strike, sigma, tau = np.broadcast_arrays(*(np.asarray(x, dtype="float64") for x in (spot, strike, sigma, tau)))
    vol = sigma * np.sqrt(tau)
    live = vol > 0
    safe = np.where(live, vol, 1.0)
    d1 = (np.log(spot / strike) + 0.5 * safe ** 2) / safe
    return spot, strike, tau, live, safe, d1


def straddle_value(spot, strike, sigma, tau):
    """Value of a call plus a put. With no time left it is the payoff |S - K|."""
    spot, strike, _, live, vol, d1 = _terms(spot, strike, sigma, tau)
    value = spot * (2.0 * ndtr(d1) - 1.0) - strike * (2.0 * ndtr(d1 - vol) - 1.0)
    return np.where(live, value, np.abs(spot - strike))[()]


def straddle_delta(spot, strike, sigma, tau):
    """Shares of stock the straddle behaves like. With no time left: +1 above the strike, -1 below."""
    spot, strike, _, live, _, d1 = _terms(spot, strike, sigma, tau)
    return np.where(live, 2.0 * ndtr(d1) - 1.0, np.sign(spot - strike))[()]


def straddle_vega(spot, strike, sigma, tau):
    """Change in value per 1.00 of vol (divide by 100 for one vol point)."""
    spot, _, tau, live, _, d1 = _terms(spot, strike, sigma, tau)
    return np.where(live, 2.0 * spot * np.exp(-0.5 * d1 ** 2) / _SQRT_2PI * np.sqrt(tau), 0.0)[()]


def implied_vol(price, spot, strike, tau, lowest: float = 1e-4, highest: float = 20.0):
    """
    The vol at which `straddle_value` equals `price` (bisection; the value rises with vol).

    NaN where there is none: no time left, a price at or below the payoff, or a price
    above the value at `highest`.
    """
    price, spot, strike, tau = np.broadcast_arrays(*(np.asarray(x, dtype="float64") for x in (price, spot, strike, tau)))
    low = np.full(price.shape, lowest)
    high = np.full(price.shape, highest)
    for _ in range(80):
        middle = 0.5 * (low + high)
        too_high = straddle_value(spot, strike, middle, tau) > price
        high = np.where(too_high, middle, high)
        low = np.where(too_high, low, middle)
    solvable = (
        (tau > 0)
        & (price > np.abs(spot - strike) + 1e-12 * spot)
        & (price > straddle_value(spot, strike, lowest, tau))
        & (price < straddle_value(spot, strike, highest, tau))
    )
    return np.where(solvable, 0.5 * (low + high), np.nan)[()]


def _path(spot_path) -> np.ndarray:
    spot = np.asarray(spot_path, dtype="float64")
    if spot.ndim != 1 or len(spot) < 2:
        raise ValueError("A path needs at least two closes: the entry day and the expiry day.")
    return spot


def _days_left(n_closes: int, days_per_year: float) -> np.ndarray:
    return (n_closes - 1 - np.arange(n_closes)) / days_per_year


def _held(delta: np.ndarray, every: int) -> np.ndarray:
    """The hedge carried overnight after each close but the last: reset every `every` closes, held in between."""
    n = len(delta) - 1
    return delta[:-1][(np.arange(n) // every) * every]


def hedged_straddle_pnl(spot_path, strike: float, sigma: float, days_per_year: float = DAYS_PER_YEAR, every: int = 1) -> np.ndarray:
    """
    Daily P&L of one straddle bought at its value on the entry day and delta-hedged every `every` closes
    (1 = every close; the hedge set on a rebalance close is held until the next one).

    Args:
        spot_path: (n + 1,) closes from the entry day to the expiry day
        strike:    the straddle's strike
        sigma:     vol implied by the entry price; used for the value and the hedge on every day

    Returns:
        (n,) P&L of each day after the entry: the change in the straddle's value minus what
        the hedge set the evening before lost. The sum is payoff - entry value - hedge P&L.
    """
    spot = _path(spot_path)
    tau = _days_left(len(spot), days_per_year)
    value = straddle_value(spot, strike, sigma, tau)
    delta = straddle_delta(spot, strike, sigma, tau)
    return np.diff(value) - _held(delta, every) * np.diff(spot)


def hedge_turnover(spot_path, strike: float, sigma: float, days_per_year: float = DAYS_PER_YEAR, every: int = 1) -> np.ndarray:
    """
    Value of stock traded at each close to keep the hedge: the opening hedge, then each change.

    Returns:
        (n,) one amount per close from the entry day to the day before expiry. Nothing is
        traded on the expiry day (exercise settles against the hedge).
    """
    spot = _path(spot_path)
    held = _held(straddle_delta(spot, strike, sigma, _days_left(len(spot), days_per_year)), every)
    return np.abs(np.diff(held, prepend=0.0)) * spot[:-1]
