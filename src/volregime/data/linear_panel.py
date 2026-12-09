"""
The inputs of the linear forecasts, built the same way from either option source.

The second holdout is quoted by a different source than the development data, and
that source lists only a few expiries a day. A claim tested there is only fair if
its inputs are built by one function from data both periods have. This module is
that function:

    one_expiry_per_band   keep, per day, the one expiry nearest 2, 4, 6 and 8 weeks
                  out, so the rich source is cut down to what the thin one lists
    thin          keep the expiries inside a days-to-expiry window (a cheap first
                  cut while a large file is read; the rule above decides)
    implied_vol   the canonical 30-day at-the-money implied vol (log_iv21) of a
                  chain, after the canonical quote filters
    symbol_panel  HAR terms, implied vol and the forward realised-vol target of one symbol
    build_panel   the above for a list of symbols

A chain here is the raw standardised table [date, act_symbol, expiration, strike,
call_put, bid, ask, vol, delta] that scripts/fetch_options.py writes. Nothing uses
the underlying price level, so splits and dividends cannot enter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volregime.data.cleaning import filter_quality, rename_iv_column, standardize_call_put
from volregime.data.surface_factors import TRAILING_RV_COLUMNS, delta_surface_factors, trailing_rv_features
from volregime.data.targets import forward_log_rv

PANEL_COLUMNS = ["date", "symbol"] + TRAILING_RV_COLUMNS + ["log_iv21", "target_rv"]

# The second option source lists one expiry about 2, 4 and 6 weeks out and one later monthly
# (three of the four before December 2025). Each band is (first, last, centre) in calendar days
# to expiry, read off the days-to-expiry of the expiries it listed between 2025-01-22 and
# 2026-03-20; no price or implied vol was looked at to set them. Its nearest expiry is
# sometimes 10 to 13 days out; the first band starts at 14, so those are dropped in both
# periods (runs/v7/preregistration.json claims nothing that uses expiries under 14 days).
EXPIRY_BANDS = ((14, 20, 14), (21, 34, 28), (35, 45, 42), (46, 66, 56))
EXPIRY_WINDOW = (EXPIRY_BANDS[0][0], EXPIRY_BANDS[-1][1])   # (fewest, most) days to expiry any band uses
NOT_IN_SECOND_SOURCE = ("QQQ", "IWM")                       # symbols the second option source does not carry


def thin(chain: pd.DataFrame, min_dte: int, max_dte: int) -> pd.DataFrame:
    """The rows whose expiry is `min_dte` to `max_dte` calendar days away, both included."""
    dte = (pd.to_datetime(chain["expiration"]) - pd.to_datetime(chain["date"])).dt.days
    return chain[dte.between(min_dte, max_dte)]


def one_expiry_per_band(chain: pd.DataFrame, bands=EXPIRY_BANDS) -> pd.DataFrame:
    """
    Per day, the rows of the one expiry closest to each band's centre; every other expiry is dropped.

    On a tie the earlier expiry is kept. A chain that already has at most one expiry per
    band and none outside them (the second source) comes back unchanged.

    Args:
        bands: (first, last, centre) in calendar days to expiry, both ends included
    """
    day = pd.to_datetime(chain["date"]).to_numpy()
    dte = pd.Series((pd.to_datetime(chain["expiration"]).to_numpy() - day) / np.timedelta64(1, "D"), index=chain.index)
    keep = pd.Series(False, index=chain.index)
    for first, last, centre in bands:
        inside = dte.between(first, last)
        distance = (dte - centre).abs().where(inside)
        nearest = inside & (distance == distance.groupby(day).transform("min"))
        keep |= nearest & (dte == dte.where(nearest).groupby(day).transform("min"))
    return chain[keep]


def implied_vol(chain: pd.DataFrame, filters: dict, exclude=None) -> pd.Series:
    """
    log_iv21 per date: the 30-day at-the-money implied vol in 21-trading-day units.

    Args:
        chain: raw rows of ONE symbol
        filters: the `filters` block of configs/data.yaml
        exclude: dates to leave out (days on which the source's implied vols are unusable)

    Returns:
        Series named log_iv21, indexed by date. Built by surface_factors.delta_surface_factors,
        the function the canonical tables use.
    """
    if chain.empty:
        return pd.Series(dtype="float64", name="log_iv21").rename_axis("date")
    rows = rename_iv_column(standardize_call_put(chain))
    rows = rows.assign(date=pd.to_datetime(rows["date"]).astype("datetime64[ns]"),
                       expiration=pd.to_datetime(rows["expiration"]).astype("datetime64[ns]"))
    if exclude is not None and len(exclude):
        rows = rows[~rows["date"].isin(pd.to_datetime(list(exclude)))]
    factors = delta_surface_factors(filter_quality(rows, filters))
    return factors.set_index("date")["log_iv21"].dropna().sort_index()


def symbol_panel(log_returns: pd.Series, log_iv21: pd.Series, horizon: int = 21) -> pd.DataFrame:
    """
    One symbol's rows: [date] + HAR terms + log_iv21 + target_rv.

    Args:
        log_returns: daily log returns indexed by date
        log_iv21: implied vol indexed by date (implied_vol)

    Returns:
        A row for every date that has all four HAR terms and an implied vol. The target
        (log realised vol over the next `horizon` days) is missing on the last `horizon`
        dates: those rows can be forecast but not yet scored.
    """
    returns = pd.Series(log_returns, dtype="float64").sort_index()
    out = trailing_rv_features(returns, horizon=horizon)
    out["log_iv21"] = pd.Series(log_iv21, dtype="float64").reindex(out.index)
    out["target_rv"] = forward_log_rv(returns, horizon)
    out = out[np.isfinite(out[TRAILING_RV_COLUMNS + ["log_iv21"]]).all(axis=1)]
    return out.rename_axis("date").reset_index()


def share_kept(chain: pd.DataFrame, bands=EXPIRY_BANDS) -> float:
    """The share of a source's (symbol, day, expiry) triples that the one-expiry-per-band rule keeps: 1.0 if the rule leaves the source as it is."""
    triples = lambda table: len(table[["act_symbol", "date", "expiration"]].drop_duplicates())
    kept = sum(triples(one_expiry_per_band(part, bands)) for _, part in chain.groupby("act_symbol"))
    return kept / triples(chain)


def build_panel(symbols: list[str], chain_of, returns: pd.DataFrame, filters: dict, bands=EXPIRY_BANDS,
                horizon: int = 21, exclude: dict | None = None, end=None, valid_from: dict | None = None) -> pd.DataFrame:
    """
    The panel of every symbol.

    Args:
        chain_of: symbol -> its raw chain (called once per symbol)
        returns: [date, symbol, log_return]
        bands: every chain is cut to one expiry per band (one_expiry_per_band)
        exclude: symbol -> dates without usable implied vols
        end: last date kept
        valid_from: symbol -> first date its ticker is this security; its earlier option rows are dropped

    Returns:
        PANEL_COLUMNS, sorted by date then symbol
    """
    returns = returns.assign(date=pd.to_datetime(returns["date"]))
    tables = []
    for symbol in symbols:
        chain = one_expiry_per_band(chain_of(symbol), bands)
        if symbol in (valid_from or {}):
            chain = chain[pd.to_datetime(chain["date"]) >= pd.Timestamp(valid_from[symbol])]
        iv = implied_vol(chain, filters, (exclude or {}).get(symbol))
        own = returns[returns["symbol"] == symbol].set_index("date")["log_return"]
        tables.append(symbol_panel(own, iv, horizon).assign(symbol=symbol))
    panel = pd.concat(tables, ignore_index=True)
    if end is not None:
        panel = panel[panel["date"] <= pd.Timestamp(end)]
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)[PANEL_COLUMNS]
