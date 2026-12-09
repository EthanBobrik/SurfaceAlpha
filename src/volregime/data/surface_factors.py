"""
Spot-free summaries of an option chain, selected by delta.

Everything here picks options by their delta, never by strike / spot, so the
result cannot be corrupted by a split- or dividend-adjusted underlying price.

    constant-maturity ATM implied vol (30 and 91 calendar days)
    25-delta put / call implied vol at 30 days  ->  skew, butterfly
    trailing realised-vol terms (HAR style)
    the volatility-history table the context encoder is built from

Used by scripts/build_canonical.py, scripts/build_surface.py and
scripts/probe_surface_factors.py, so the three always agree.
"""

import numpy as np
import pandas as pd

FACTOR_COLUMNS = ["atm_iv", "log_iv21", "term_slope", "skew", "fly"]
TRAILING_RV_COLUMNS = ["log_rv5", "log_rv21", "log_rv63", "abs_r1"]
ANCHOR_COLUMNS = TRAILING_RV_COLUMNS + ["log_iv21", "term_slope", "skew", "fly"]

_NEAR_DAYS = 30      # ~21 trading days, the forecast horizon
_FAR_DAYS = 91
_VOL_HISTORY_COLUMNS = [
    "date", "act_symbol",
    "hv_current", "hv_week_ago", "hv_month_ago",
    "hv_year_high", "hv_year_high_date", "hv_year_low", "hv_year_low_date",
    "iv_current", "iv_week_ago", "iv_month_ago",
    "iv_year_high", "iv_year_high_date", "iv_year_low", "iv_year_low_date",
]


def _constant_maturity(per_expiry: pd.DataFrame, target_days: int) -> pd.Series:
    """
    Interpolate implied vol to a fixed maturity, linearly in total variance.

    Args:
        per_expiry: [date, dte, iv], one row per (date, expiry)
        target_days: maturity to interpolate to, in calendar days

    Returns:
        Series indexed by date. If only one side of the target is quoted, the
        nearest expiry is used when it lies within [target/2, target*2].
    """
    if per_expiry.empty:
        return pd.Series(dtype="float64")
    df = per_expiry.sort_values(["date", "dte"])
    below = df[df["dte"] <= target_days].groupby("date").last()
    above = df[df["dte"] >= target_days].groupby("date").first()
    both = below.join(above, how="outer", lsuffix="_lo", rsuffix="_hi")

    lo_d, hi_d = both["dte_lo"], both["dte_hi"]
    lo_w, hi_w = both["iv_lo"] ** 2 * lo_d, both["iv_hi"] ** 2 * hi_d
    span = (hi_d - lo_d).where(hi_d > lo_d)
    weight = ((target_days - lo_d) / span).fillna(0.0)
    interpolated = np.sqrt((lo_w + weight * (hi_w - lo_w)) / target_days)

    lo_only = both["iv_lo"].where(lo_d >= target_days / 2)
    hi_only = both["iv_hi"].where(hi_d <= target_days * 2)
    out = interpolated.where(lo_d.notna() & hi_d.notna())
    out = out.fillna(lo_only.where(hi_d.isna())).fillna(hi_only.where(lo_d.isna()))
    return out.dropna()


def delta_surface_factors(chain: pd.DataFrame) -> pd.DataFrame:
    """
    Per-date surface factors for ONE symbol.

    Args:
        chain: cleaned option rows with [date, expiration, call_put ('C'/'P'), iv, delta]

    Returns:
        DataFrame [date] + FACTOR_COLUMNS, one row per date with an ATM quote:
            atm_iv      30-day at-the-money implied vol (annualised)
            log_iv21    log of atm_iv scaled to the 21-trading-day horizon
            term_slope  log(91-day ATM / 30-day ATM)
            skew        (25-delta put - 25-delta call) / ATM, at 30 days
            fly         mean of the two 25-delta vols / ATM - 1, at 30 days
    """
    empty = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                          **{c: pd.Series(dtype="float64") for c in FACTOR_COLUMNS}})
    if chain.empty:
        return empty

    date = pd.to_datetime(chain["date"])
    dte = (pd.to_datetime(chain["expiration"]) - date).dt.days
    delta, is_call = chain["delta"], chain["call_put"] == "C"
    label = np.select(
        [delta.abs().between(0.40, 0.60),
         ~is_call & delta.between(-0.30, -0.20),
         is_call & delta.between(0.20, 0.30)],
        ["atm", "put25", "call25"], default="",
    )
    used = pd.DataFrame({"date": date.values, "dte": dte.values, "label": label, "iv": chain["iv"].values})
    used = used[(used["label"] != "") & used["dte"].between(7, 200)]
    if used.empty:
        return empty

    per_expiry = used.groupby(["label", "date", "dte"], as_index=False)["iv"].mean()
    by_label = {name: g[["date", "dte", "iv"]] for name, g in per_expiry.groupby("label")}
    blank = pd.DataFrame(columns=["date", "dte", "iv"])

    atm_near = _constant_maturity(by_label.get("atm", blank), _NEAR_DAYS)
    atm_far = _constant_maturity(by_label.get("atm", blank), _FAR_DAYS)
    put25 = _constant_maturity(by_label.get("put25", blank), _NEAR_DAYS)
    call25 = _constant_maturity(by_label.get("call25", blank), _NEAR_DAYS)

    out = pd.DataFrame({"atm_iv": atm_near})
    out["log_iv21"] = np.log(out["atm_iv"] * np.sqrt(21.0 / 252.0))
    out["term_slope"] = np.log(atm_far.reindex(out.index) / out["atm_iv"])
    put25, call25 = put25.reindex(out.index), call25.reindex(out.index)
    out["skew"] = (put25 - call25) / out["atm_iv"]
    out["fly"] = (put25 + call25) / 2.0 / out["atm_iv"] - 1.0
    out = out.rename_axis("date").reset_index()
    out["date"] = pd.to_datetime(out["date"])
    return out[["date"] + FACTOR_COLUMNS]


def trailing_rv_features(log_returns: pd.Series, horizon: int = 21) -> pd.DataFrame:
    """
    HAR-style trailing realised-vol terms, using returns up to and including each date.

    All terms are scaled to `horizon`-day units, so they are directly comparable
    with the forward-RV target sqrt(sum of the next `horizon` squared returns).

    Args:
        log_returns: daily log returns in date order

    Returns:
        DataFrame with TRAILING_RV_COLUMNS, same index as the input
    """
    r2 = log_returns ** 2
    out = pd.DataFrame(index=log_returns.index)
    for window in (5, 21, 63):
        out[f"log_rv{window}"] = np.log(np.sqrt(horizon * r2.rolling(window).mean()).clip(lower=1e-6))
    out["abs_r1"] = log_returns.abs() * np.sqrt(horizon)
    return out


def _rolling_extremes(series: pd.Series, prefix: str, window: int = 252) -> pd.DataFrame:
    """current / week-ago / month-ago values and the trailing-year high and low (with their dates)."""
    s = series.dropna()
    out = pd.DataFrame(index=s.index)
    out[f"{prefix}_current"] = s
    out[f"{prefix}_week_ago"] = s.shift(5)
    out[f"{prefix}_month_ago"] = s.shift(21)
    if s.empty:
        for col in ("year_high", "year_high_date", "year_low", "year_low_date"):
            out[f"{prefix}_{col}"] = pd.Series(dtype="float64")
        return out

    roll = s.rolling(window, min_periods=1)
    position = np.arange(len(s))
    window_start = np.maximum(position - window + 1, 0)
    dates = s.index.to_numpy()
    out[f"{prefix}_year_high"] = roll.max()
    out[f"{prefix}_year_low"] = roll.min()
    out[f"{prefix}_year_high_date"] = dates[window_start + roll.apply(np.argmax, raw=True).to_numpy().astype(int)]
    out[f"{prefix}_year_low_date"] = dates[window_start + roll.apply(np.argmin, raw=True).to_numpy().astype(int)]
    return out


def vol_history_from_atm_iv(atm_iv: pd.Series, adj_close: pd.Series, symbol: str) -> pd.DataFrame:
    """
    Build the volatility-history table (DoltHub schema) for ONE symbol.

    Args:
        atm_iv:    30-day ATM implied vol indexed by date (from delta_surface_factors)
        adj_close: adjusted close indexed by date (adjusted is right for returns)
        symbol:    written to the act_symbol column

    Returns:
        One row per date with an implied vol. Historical vol is the 21-day
        realised vol (annualised) as of that date.
    """
    atm_iv = pd.to_numeric(atm_iv, errors="coerce").astype("float64").dropna().sort_index()
    if atm_iv.empty:
        return pd.DataFrame(columns=_VOL_HISTORY_COLUMNS)
    atm_iv.index = pd.to_datetime(atm_iv.index)
    prices = adj_close.sort_index()
    prices.index = pd.to_datetime(prices.index)
    hv = np.log(prices / prices.shift(1)).rolling(21).std() * np.sqrt(252.0)

    iv_stats = _rolling_extremes(atm_iv, "iv")
    hv_stats = _rolling_extremes(hv, "hv").reindex(iv_stats.index, method="ffill")
    out = iv_stats.join(hv_stats).rename_axis("date").reset_index()
    out["act_symbol"] = symbol
    return out[_VOL_HISTORY_COLUMNS]
