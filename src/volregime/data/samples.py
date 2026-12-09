"""
Assemble the model-ready samples of one symbol as stacked arrays.

One sample = one (date t, symbol) with everything known at the close of t:

    surface       (6, 12, 20)   option surface on t
    returns       (L, F)        returns features for the L trading days ending ON t
    vol_history   (11,)         implied / historical vol ranks, momentum, days since extremes
    market_state  (6,)          VIX, SPY return and trend / range indicators, T-bill rate
    anchors       (8,)          trailing realised-vol terms and delta-selected surface factors
    targets       (3,)          [log forward RV over t+1..t+h, tail indicator, regime label]

The arrays of a symbol share one row order, recorded in the sample index.
"""

import numpy as np
import pandas as pd

from .feature_eng import build_market_state_vector, build_returns_features
from .surface_builder import build_surfaces
from .surface_factors import ANCHOR_COLUMNS, TRAILING_RV_COLUMNS, trailing_rv_features
from .targets import compute_regime_label

VOL_HISTORY_COLUMNS = [
    "iv_rank", "hv_rank", "vol_risk_premium",
    "iv_momentum_short", "iv_momentum_medium",
    "hv_momentum_short", "hv_momentum_medium",
    "days_since_iv_year_high", "days_since_iv_year_low",
    "days_since_hv_year_high", "days_since_hv_year_low",
]
ARRAY_NAMES = ["surface", "returns", "vol_history", "market_state", "anchors", "targets"]


def _as_days(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[D]")


def _tail_indicator(rv: np.ndarray, method: str, threshold_value: float) -> np.ndarray:
    """
    1 where the forward RV exceeds the `threshold_value`-th percentile of the forward
    RVs of this symbol's EARLIER samples (expanding window), else 0.
    """
    if method != "percentile":
        raise ValueError(f"Tail method {method!r} is not supported by the stacked build (use 'percentile')")
    threshold = pd.Series(rv).expanding().quantile(threshold_value / 100.0).shift(1)
    return (pd.Series(rv) > threshold).to_numpy(dtype=np.float32)   # NaN threshold (first sample) -> 0


def build_symbol_samples(
    symbol: str,
    options: pd.DataFrame,
    underlying: pd.DataFrame,
    market_state: pd.DataFrame,
    vol_history: pd.DataFrame,
    surface_factors: pd.DataFrame,
    config: dict,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, int]]:
    """
    Build every sample of one symbol.

    Args:
        options:         canonical option rows of the symbol
        underlying:      canonical underlying rows of the symbol (with log_return)
        market_state:    canonical market-state table (all dates)
        vol_history:     canonical vol-history rows of the symbol
        surface_factors: canonical surface-factor rows of the symbol
        config:          merged config from load_config()

    Returns:
        arrays:  dict of stacked arrays (ARRAY_NAMES), all with the same first dimension
        index:   DataFrame [date, symbol, row, obs_frequency, is_gap_filled, n_observed_cells]
        skipped: counts of candidate dates dropped, by reason
    """
    data_cfg = config["data"]
    L = int(data_cfg["returns"]["lookback_window"])
    h = int(data_cfg["targets"]["forward_horizon"])
    min_cells = int(data_cfg["surface"].get("min_observed_cells", 1))
    skipped = {"no_price": 0, "no_returns_history": 0, "no_forward_returns": 0,
               "no_market_state": 0, "sparse_surface": 0}

    # ── per-day series on the symbol's own trading calendar ──
    und = underlying.sort_values("date").reset_index(drop=True)
    und_days = _as_days(und["date"])
    market = market_state.assign(_day=_as_days(market_state["date"])).set_index("_day")
    und = und.assign(spy_return=market["spy_return"].reindex(und_days).fillna(0.0).to_numpy()
                     if "spy_return" in market.columns else 0.0)
    log_return = und["log_return"].astype("float64")

    returns_features = build_returns_features(und, data_cfg["returns"])           # (T, F)
    trailing = trailing_rv_features(log_return, horizon=h)                        # (T, 4)
    forward_rv = np.sqrt((log_return ** 2).rolling(h).sum().shift(-h)).to_numpy() # RV over t+1 .. t+h
    history_ok = log_return.rolling(L).count().to_numpy() == L                    # L real returns ending on t

    # ── surfaces for every date with options ──
    surf_days, surfaces, n_observed = build_surfaces(options, data_cfg)
    obs_frequency = (options.assign(_day=_as_days(options["date"])).groupby("_day")["obs_frequency"].first()
                     if "obs_frequency" in options.columns else pd.Series(dtype="object"))

    # ── keep the dates where every input and the target exist ──
    position = np.searchsorted(und_days, surf_days)
    has_price = (position < len(und_days)) & (und_days[np.minimum(position, len(und_days) - 1)] == surf_days)
    position = np.where(has_price, position, 0)
    reasons = {
        "no_price": ~has_price,
        "no_returns_history": ~history_ok[position],
        "no_forward_returns": ~np.isfinite(forward_rv[position]),
        "no_market_state": ~np.isin(surf_days, market.index.to_numpy()),
        "sparse_surface": n_observed < min_cells,
    }
    keep = np.ones(len(surf_days), dtype=bool)
    for name, bad in reasons.items():    # each date is counted under the first reason that drops it
        skipped[name] = int((bad & keep).sum())
        keep &= ~bad

    days, position = surf_days[keep], position[keep]
    n = len(days)

    # ── inputs ──
    windows = np.lib.stride_tricks.sliding_window_view(returns_features, L, axis=0)   # (T-L+1, F, L)
    returns = np.ascontiguousarray(windows[position - L + 1].transpose(0, 2, 1))       # (n, L, F)

    vh = vol_history.assign(_day=_as_days(vol_history["date"])).drop_duplicates("_day").set_index("_day")
    vh_array = vh.reindex(days).reindex(columns=VOL_HISTORY_COLUMNS).to_numpy(dtype=np.float32)

    market_rows = market.loc[days]
    market_array = np.stack([build_market_state_vector(row, data_cfg["market_state"])
                             for _, row in market_rows.iterrows()]) if n else np.zeros((0, 0), np.float32)

    factors = surface_factors.assign(_day=_as_days(surface_factors["date"])).drop_duplicates("_day").set_index("_day")
    anchors = pd.concat(
        [trailing.iloc[position].reset_index(drop=True),
         factors.reindex(days).reindex(columns=[c for c in ANCHOR_COLUMNS if c not in TRAILING_RV_COLUMNS])
                .reset_index(drop=True)],
        axis=1,
    )[ANCHOR_COLUMNS].to_numpy(dtype=np.float32)

    # ── targets ──
    rv = forward_rv[position]
    log_rv = np.log(np.maximum(rv, 1e-10))
    tail = _tail_indicator(rv, data_cfg["targets"]["tail_threshold_method"],
                           float(data_cfg["targets"]["tail_threshold_value"]))
    regime_cfg = config["backtest"]["regime_identification"]
    regime = np.array([
        compute_regime_label(und.iloc[max(0, p - 249): p + 1], market_rows.iloc[i], regime_cfg)
        for i, p in enumerate(position)
    ], dtype=np.float32)
    targets = np.stack([log_rv, tail, regime], axis=1).astype(np.float32) if n else np.zeros((0, 3), np.float32)

    arrays = {
        "surface": surfaces[keep],
        "returns": returns.astype(np.float32),
        "vol_history": vh_array,
        "market_state": market_array.astype(np.float32),
        "anchors": anchors,
        "targets": targets,
    }
    index = pd.DataFrame({
        "date": days.astype(str),
        "symbol": symbol,
        "row": np.arange(n),
        "obs_frequency": obs_frequency.reindex(days).fillna("daily").to_numpy() if len(obs_frequency) else "daily",
        "is_gap_filled": False,
        "n_observed_cells": n_observed[keep],
    })
    return arrays, index, skipped
