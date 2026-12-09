"""
Trading a volatility forecast against implied volatility with hedged straddles.

For every forecast (made after the close of day t for the next 21 trading days):

    1. On day t + 1, take the at-the-money straddle that expires about 30 calendar days
       later, at that day's closing bid and ask. The forecast's own day is never traded:
       its quotes fed the forecast, and a stale quote would look like a bargain.
    2. Hold it to expiry, delta-hedged at every close (portfolio/straddle.py).
    3. A long position pays more than the mid price and a short one receives less, by a
       fraction of the quoted half-spread. The hedge pays a cost per dollar of stock traded.

A book is a set of weights over those trades, positive = long. P&L is reported per
dollar of premium (unit="premium") or per vol point of vega (unit="vega").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volregime.portfolio.straddle import (
    DAYS_PER_YEAR,
    hedge_turnover,
    hedged_straddle_pnl,
    implied_vol,
    straddle_vega,
)

RULES = ("short_all", "sign", "cross_section")
LONG_RULES = ("long_all", "long_top")

_STRADDLE_COLUMNS = ["date", "symbol", "expiration", "strike", "spot", "bid", "ask"]
_TRADE_COLUMNS = ["signal_date", "symbol", "entry_date", "expiry_date", "expiration", "strike", "spot", "bid", "ask",
                  "premium", "half_spread", "sigma", "vega", "n_days", "gross", "hedge_cost"]
_DAILY_COLUMNS = ["trade", "date", "gross", "hedge_cost"]


def select_straddles(
    chain: pd.DataFrame,
    target_days: int = 30,
    tolerance_days: int = 7,
    max_strike_gap: float = 0.025,
) -> pd.DataFrame:
    """
    One at-the-money straddle per symbol and day.

    A strike counts only if its call and its put both have a real quote (a bid above zero
    and an ask not below it) and it lies within `max_strike_gap` of spot. Among those, the
    expiry closest to `target_days` calendar days wins (the shorter one on a tie, and none
    further than `tolerance_days` from the target), then the strike closest to spot.

    Args:
        chain: date, symbol, expiration, strike, call_put ("C"/"P"), bid, ask, spot

    Returns:
        date, symbol, expiration, strike, spot, bid, ask — bid and ask of the straddle (call + put)
    """
    contract = ["date", "symbol", "expiration", "strike"]
    quoted = chain[(chain["bid"] > 0) & (chain["ask"] >= chain["bid"])]
    calls = quoted.loc[quoted["call_put"] == "C", contract + ["spot", "bid", "ask"]]
    puts = quoted.loc[quoted["call_put"] == "P", contract + ["bid", "ask"]]
    both = calls.merge(puts, on=contract, suffixes=("_call", "_put"))

    both["days"] = (both["expiration"] - both["date"]).dt.days
    both["days_off"] = (both["days"] - target_days).abs()
    both["strike_gap"] = (both["strike"] / both["spot"] - 1.0).abs()
    usable = both[(both["days_off"] <= tolerance_days) & (both["strike_gap"] <= max_strike_gap)]
    best = (usable.sort_values(["date", "symbol", "days_off", "days", "strike_gap", "strike"])
            .drop_duplicates(["date", "symbol"]))

    out = best[["date", "symbol", "expiration", "strike", "spot"]].copy()
    out["bid"] = best["bid_call"] + best["bid_put"]
    out["ask"] = best["ask_call"] + best["ask_put"]
    return out[_STRADDLE_COLUMNS].reset_index(drop=True)


def spot_path(close: pd.Series, entry_date, expiration, entry_spot: float) -> pd.Series | None:
    """
    The stock's closes from the entry day to the expiry day, in the units of the entry day.

    The price file is adjusted for splits that came later; the option's strike and spot are
    not. Rescaling the closes so the first one equals `entry_spot` puts the path in the
    option's units, and a split during the trade (which adjusts the contract) changes nothing.

    Args:
        close:      closes indexed by trading day, in date order
        expiration: the option's expiry; on a closed day the last open day before it is used

    Returns:
        The path, or None when it cannot be built: no close on the entry day, prices that end
        before the expiry, a missing close in between, or no day left after the entry.
    """
    if entry_date not in close.index or close.index[-1] < expiration:
        return None
    window = close.loc[entry_date:expiration]
    if len(window) < 2 or window.isna().any():
        return None
    return window * (entry_spot / window.iloc[0])


def build_trades(
    signals: pd.DataFrame,
    straddles: pd.DataFrame,
    closes: dict[str, pd.Series],
    hedge_cost_bps: float = 7.0,
    days_per_year: float = DAYS_PER_YEAR,
    hedge_every: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One long hedged straddle per signal, opened on the next trading day and held to expiry.

    A signal is skipped (never moved to a later day) when the day after it has no straddle,
    the prices do not reach the expiry, or the quoted price implies no vol.

    Args:
        signals:        date, symbol — the days forecasts were made
        straddles:      output of select_straddles
        closes:         symbol -> closes indexed by trading day
        hedge_cost_bps: cost of each hedge trade, per dollar of stock traded
        hedge_every:    rebalance the hedge every this many closes (1 = daily)

    Returns:
        trades: one row per trade, numbered 0..n-1 —
                signal_date, symbol, entry_date, expiry_date, expiration, strike, spot, bid, ask,
                premium (mid), half_spread, sigma (implied at the mid), vega (per 1.00 of vol),
                n_days (trading days held), gross (P&L of ONE LONG straddle bought at the mid,
                in dollars), hedge_cost (dollars)
        daily:  trade, date, gross, hedge_cost — one row per trade and day from entry to expiry
    """
    plans = []
    for symbol, group in signals[["date", "symbol"]].drop_duplicates().groupby("symbol", sort=True):
        close = closes.get(symbol)
        if close is None:
            continue
        signal_dates = pd.DatetimeIndex(group["date"])
        next_day = close.index.searchsorted(signal_dates, side="right")
        has_next = next_day < len(close)
        plans.append(pd.DataFrame({
            "signal_date": signal_dates[has_next],
            "symbol": symbol,
            "entry_date": close.index[next_day[has_next]],
        }))
    if not plans:
        return pd.DataFrame(columns=_TRADE_COLUMNS), pd.DataFrame(columns=_DAILY_COLUMNS)
    plan = (pd.concat(plans, ignore_index=True)
            .merge(straddles.rename(columns={"date": "entry_date"}), on=["symbol", "entry_date"], how="inner")
            .sort_values(["signal_date", "symbol"]))

    rows, daily = [], []
    for quote in plan.itertuples(index=False):
        path = spot_path(closes[quote.symbol], quote.entry_date, quote.expiration, quote.spot)
        if path is None:
            continue
        n_days = len(path) - 1
        tau = n_days / days_per_year
        premium = 0.5 * (quote.bid + quote.ask)
        sigma = float(implied_vol(premium, quote.spot, quote.strike, tau))
        if not np.isfinite(sigma):
            continue
        spot = path.to_numpy()
        gross = np.r_[0.0, hedged_straddle_pnl(spot, quote.strike, sigma, days_per_year, hedge_every)]
        cost = np.r_[hedge_cost_bps * 1e-4 * hedge_turnover(spot, quote.strike, sigma, days_per_year, hedge_every), 0.0]
        daily.append(pd.DataFrame({"trade": len(rows), "date": path.index, "gross": gross, "hedge_cost": cost}))
        rows.append({
            "signal_date": quote.signal_date, "symbol": quote.symbol, "entry_date": quote.entry_date,
            "expiry_date": path.index[-1], "expiration": quote.expiration, "strike": quote.strike,
            "spot": quote.spot, "bid": quote.bid, "ask": quote.ask,
            "premium": premium, "half_spread": 0.5 * (quote.ask - quote.bid), "sigma": sigma,
            "vega": float(straddle_vega(quote.spot, quote.strike, sigma, tau)), "n_days": n_days,
            "gross": float(gross.sum()), "hedge_cost": float(cost.sum()),
        })
    if not rows:
        return pd.DataFrame(columns=_TRADE_COLUMNS), pd.DataFrame(columns=_DAILY_COLUMNS)
    return pd.DataFrame(rows)[_TRADE_COLUMNS], pd.concat(daily, ignore_index=True)[_DAILY_COLUMNS]


def positions(dates: np.ndarray, gap: np.ndarray, rule: str, share: float | None = None) -> np.ndarray:
    """
    Weights of one day's straddles from the forecast gap, positive = long.

    `gap` is forecast log vol minus implied log vol. Each day's weights add up to 1 in
    absolute value; a row with no gap gets 0.

        short_all      sell every straddle, equal weights (ignores the size of the gap)
        sign           buy where the forecast is above implied, sell where it is below
        cross_section  buy the names above the day's median gap and sell those below it,
                       half the weight on each side; needs at least one name on each side
        long_all       buy every straddle, equal weights (long only)
        long_top       buy the ceil(share x n) highest-scored names of the day, equal weights (long only)

    Args:
        dates: (N,) day of each row
        gap:   (N,) forecast gap; NaN = no position
    """
    if rule not in RULES + LONG_RULES:
        raise ValueError(f"Unknown rule {rule!r}: use one of {RULES + LONG_RULES}.")
    day = pd.Series(np.asarray(dates))
    gap = pd.Series(np.asarray(gap, dtype="float64"))
    known = gap.notna()
    if rule in LONG_RULES:
        if rule == "long_top":
            if share is None or not 0 < share <= 1:
                raise ValueError("long_top needs a share in (0, 1].")
            count = np.ceil(share * known.groupby(day).transform("sum"))
            known &= gap.groupby(day).rank(ascending=False, method="first") <= count
        return (known / known.groupby(day).transform("sum").clip(lower=1)).to_numpy(dtype="float64")

    if rule == "short_all":
        side = -known.astype("float64")
    elif rule == "sign":
        side = np.sign(gap).where(known, 0.0)
    else:
        side = np.sign(gap - gap.groupby(day).transform("median")).where(known, 0.0)

    n_long = (side > 0).groupby(day).transform("sum").to_numpy(dtype="float64")
    n_short = (side < 0).groupby(day).transform("sum").to_numpy(dtype="float64")
    side = side.to_numpy()
    if rule == "cross_section":
        both_sides = (n_long > 0) & (n_short > 0)
        per_name = np.where(side > 0, 0.5 / np.maximum(n_long, 1.0), 0.5 / np.maximum(n_short, 1.0))
        return np.where(both_sides, side * per_name, 0.0)
    return side / np.maximum(n_long + n_short, 1.0)


def _unit(trades: pd.DataFrame, unit: str) -> np.ndarray:
    if unit == "premium":
        return trades["premium"].to_numpy(dtype="float64")
    if unit == "vega":
        return trades["vega"].to_numpy(dtype="float64") / 100.0
    raise ValueError(f"Unknown unit {unit!r}: use 'premium' or 'vega'.")


def trade_pnl(trades: pd.DataFrame, weights: np.ndarray, spread_fraction: float = 1.0, unit: str = "premium") -> np.ndarray:
    """
    Net P&L of each trade at the given weight, per unit of premium or per vol point of vega.

    A weight of +1 buys one unit's worth of the straddle, -1 sells it. Either way the
    position pays `spread_fraction` of the quoted half-spread and the hedge cost.
    """
    weights = np.asarray(weights, dtype="float64")
    cost = spread_fraction * trades["half_spread"].to_numpy() + trades["hedge_cost"].to_numpy()
    return (weights * trades["gross"].to_numpy() - np.abs(weights) * cost) / _unit(trades, unit)


def cohort_pnl(trades: pd.DataFrame, weights: np.ndarray, spread_fraction: float = 1.0, unit: str = "premium") -> pd.Series:
    """Net P&L of the trades opened for each signal day, indexed by signal day."""
    per_trade = pd.Series(trade_pnl(trades, weights, spread_fraction, unit))
    return per_trade.groupby(trades["signal_date"].to_numpy()).sum().sort_index()


def daily_pnl(
    trades: pd.DataFrame,
    daily: pd.DataFrame,
    weights: np.ndarray,
    spread_fraction: float = 1.0,
    unit: str = "premium",
) -> pd.Series:
    """
    Net P&L of the whole book on each calendar day, with every open straddle valued at its entry vol.

    The spread is paid on the entry day. The total over all days equals the total of trade_pnl.
    """
    weights = np.asarray(weights, dtype="float64")
    unit_size = _unit(trades, unit)
    trade = daily["trade"].to_numpy()
    amount = (weights[trade] * daily["gross"].to_numpy() - np.abs(weights[trade]) * daily["hedge_cost"].to_numpy()) / unit_size[trade]
    book = pd.Series(amount).groupby(daily["date"].to_numpy()).sum()
    spread = -np.abs(weights) * spread_fraction * trades["half_spread"].to_numpy() / unit_size
    paid = pd.Series(spread).groupby(trades["entry_date"].to_numpy()).sum()
    return book.add(paid, fill_value=0.0).sort_index()


def rank_ic(dates: np.ndarray, gap: np.ndarray, realised: np.ndarray, min_names: int = 3) -> pd.Series:
    """
    Each day's rank correlation, across names, between the forecast gap and what the long straddle made.

    Days with fewer than `min_names` complete rows, or with no spread in either column, are left out.
    """
    frame = pd.DataFrame({"date": np.asarray(dates), "gap": np.asarray(gap, dtype="float64"),
                          "realised": np.asarray(realised, dtype="float64")}).dropna()
    out = {}
    for date, rows in frame.groupby("date"):
        if len(rows) < min_names:
            continue
        ic = rows["gap"].rank().corr(rows["realised"].rank())
        if np.isfinite(ic):
            out[date] = ic
    return pd.Series(out, dtype="float64").sort_index()
