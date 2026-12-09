"""
Features from what was traded and what is held, and a short-dated implied vol.

Everything else in the project reads option prices. These read volume and open
interest, which the price-based inputs cannot contain, from the raw source rows
[date, expiration, type ('call'/'put'), bid, ask, volume, open_interest,
implied_volatility, delta, gamma] of ONE symbol:

    net_gamma        (calls' open interest x gamma - puts') / (calls' + puts')
    pc_volume        log((put volume + 1) / (call volume + 1)), last 5 trading days
    volume_surprise  log(mean daily volume, last 5 days / mean, last 63 days)
    volume_over_oi   log((mean daily volume, last 5 days + 1) / (open interest + 1))
    7-day implied vol, at the money, from expiries 1 to 60 days out

Only contracts 1 to 60 calendar days from expiry are counted. A day's open
interest is the count before that day's trading, so every feature of day t is
known at the close of day t, and none looks past it.

The definitions were fixed in runs/v7/preregistration.json before any was computed.
"""

import numpy as np
import pandas as pd

from volregime.data.cleaning import filter_quality
from volregime.data.surface_factors import _constant_maturity

FLOW_COLUMNS = ["net_gamma", "pc_volume", "volume_surprise", "volume_over_oi"]
TOTAL_COLUMNS = ["call_volume", "put_volume", "call_oi_gamma", "put_oi_gamma", "open_interest"]
MIN_DTE, MAX_DTE = 1, 60
SHORT_DAYS = 7
_WEEK, _QUARTER = 5, 63          # trading days
_HOLE_DAYS = 5                   # longest market closure since 2009 (Sandy): Friday to Wednesday


def _days_to_expiry(chain: pd.DataFrame) -> pd.Series:
    return (pd.to_datetime(chain["expiration"]) - pd.to_datetime(chain["date"])).dt.days


def daily_totals(chain: pd.DataFrame) -> pd.DataFrame:
    """
    Per-day sums over the contracts 1 to 60 days from expiry.

    Args:
        chain: raw rows [date, expiration, type, volume, open_interest, gamma], any order

    Returns:
        TOTAL_COLUMNS indexed by date. The sums of two pieces of a chain add up to
        the sums of the whole, so a large file can be read piece by piece.
    """
    near = chain[_days_to_expiry(chain).between(MIN_DTE, MAX_DTE)]
    is_call = (near["type"].astype(str) == "call").to_numpy()
    volume = near["volume"].to_numpy(dtype="float64", na_value=0.0)
    held = near["open_interest"].to_numpy(dtype="float64", na_value=0.0)
    held_gamma = held * near["gamma"].to_numpy(dtype="float64", na_value=0.0)
    parts = pd.DataFrame({
        "date": pd.to_datetime(near["date"]).to_numpy(),
        "call_volume": np.where(is_call, volume, 0.0), "put_volume": np.where(is_call, 0.0, volume),
        "call_oi_gamma": np.where(is_call, held_gamma, 0.0), "put_oi_gamma": np.where(is_call, 0.0, held_gamma),
        "open_interest": held,
    })
    return parts.groupby("date")[TOTAL_COLUMNS].sum()


def flow_features(totals: pd.DataFrame) -> pd.DataFrame:
    """
    The four flow features from daily totals.

    Args:
        totals: TOTAL_COLUMNS indexed by date, one row per trading day (daily_totals)

    Returns:
        [date] + FLOW_COLUMNS. A feature is missing until its window is full
        (5 or 63 trading days) and where its ratio is undefined. Windows start again
        after a hole in the file (more than 5 calendar days without a row).
    """
    t = totals.sort_index()
    # shortcut: a missing day shorter than the hole limit is not noticed; line rows up on a trading calendar if that matters.
    stretch = (t.index.to_series().diff().dt.days > _HOLE_DAYS).cumsum()

    def rolling(values: pd.Series, days: int, how: str) -> pd.Series:
        return getattr(values.groupby(stretch).rolling(days), how)().droplevel(0)

    volume = t["call_volume"] + t["put_volume"]
    gamma = t["call_oi_gamma"] + t["put_oi_gamma"]
    week_mean = rolling(volume, _WEEK, "mean")
    quarter_mean = rolling(volume, _QUARTER, "mean")

    out = pd.DataFrame(index=t.index)
    out["net_gamma"] = (t["call_oi_gamma"] - t["put_oi_gamma"]) / gamma          # 0 / 0 is missing
    out["pc_volume"] = np.log((rolling(t["put_volume"], _WEEK, "sum") + 1.0) / (rolling(t["call_volume"], _WEEK, "sum") + 1.0))
    out["volume_surprise"] = np.log(week_mean.where(week_mean > 0) / quarter_mean.where(quarter_mean > 0))
    out["volume_over_oi"] = np.log((week_mean + 1.0) / (t["open_interest"] + 1.0))
    return out.rename_axis("date").reset_index()[["date"] + FLOW_COLUMNS]


def atm_quotes(chain: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    At-the-money quotes 1 to 60 days from expiry that pass the canonical quote filters.

    Args:
        chain: raw rows [date, expiration, bid, ask, implied_volatility, delta]
        filters: the `filters` block of configs/data.yaml

    Returns:
        [date, dte, iv], one row per quote with 0.40 <= |delta| <= 0.60
    """
    dte = _days_to_expiry(chain)
    near = chain.loc[dte.between(MIN_DTE, MAX_DTE) & chain["delta"].abs().between(0.40, 0.60)]
    near = near.assign(iv=near["implied_volatility"].astype("float64"), dte=dte.loc[near.index])
    good = filter_quality(near, filters)
    return pd.DataFrame({"date": pd.to_datetime(good["date"]).to_numpy(), "dte": good["dte"].to_numpy(),
                         "iv": good["iv"].to_numpy()})


def short_atm_iv(quotes: pd.DataFrame, target_days: int = SHORT_DAYS) -> pd.Series:
    """
    At-the-money implied vol at a constant `target_days` calendar days.

    Args:
        quotes: [date, dte, iv] (atm_quotes)

    Returns:
        annualised implied vol indexed by date: the mean per expiry, interpolated
        across expiries in total variance (surface_factors._constant_maturity)
    """
    if quotes.empty:
        return pd.Series(dtype="float64")
    per_expiry = quotes.groupby(["date", "dte"], as_index=False)["iv"].mean()
    return _constant_maturity(per_expiry, target_days)


def symbol_features(pieces, filters: dict) -> pd.DataFrame:
    """
    All features of ONE symbol from its raw rows, read piece by piece.

    Args:
        pieces: iterable of raw-row DataFrames (for example the row groups of the source file);
                a day may be split across pieces
        filters: the `filters` block of configs/data.yaml

    Returns:
        [date, iv7] + FLOW_COLUMNS, one row per day with a contract 1 to 60 days from
        expiry, in date order. iv7 is the annualised 7-day at-the-money implied vol.
    """
    totals, quotes = [], []
    for piece in pieces:
        if len(piece):
            totals.append(daily_totals(piece))
            quotes.append(atm_quotes(piece, filters))
    if not totals:
        return pd.DataFrame(columns=["date", "iv7"] + FLOW_COLUMNS)
    features = flow_features(pd.concat(totals).groupby(level=0).sum())
    features.insert(1, "iv7", short_atm_iv(pd.concat(quotes, ignore_index=True)).reindex(features["date"]).to_numpy())
    return features
