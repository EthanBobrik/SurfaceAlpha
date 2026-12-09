"""
How much ranking skill the long/short straddle book needs to cover its costs.

The book of portfolio/variance_premium.py buys the names whose forecast is furthest
above implied vol and sells those furthest below. Its P&L rises with how well the
forecast ranks the names (the rank IC). Two paths from an unskilled to a perfect
forecast trace that relation:

    blend   move a real forecast's gap toward the perfect forecast's in steps
    noise   add noise to the perfect forecast's gap

Blending is optimistic (the added skill is exactly the part that pays); noise is
closer to a forecast that is right on average and wrong in detail. The two together
give a band for the rank IC at which the book breaks even at each cost level.
"""

import numpy as np
import pandas as pd

from volregime.portfolio.variance_premium import cohort_pnl, positions, rank_ic


def blended_gap(base: np.ndarray, perfect: np.ndarray, share: float) -> np.ndarray:
    """`base` moved a `share` of the way to `perfect` (0 = base, 1 = perfect); a missing gap stays missing."""
    base, perfect = np.asarray(base, dtype="float64"), np.asarray(perfect, dtype="float64")
    return (1.0 - share) * base + share * perfect


def noisy_gap(perfect: np.ndarray, noise_sd: float, rng: np.random.Generator) -> np.ndarray:
    """The perfect forecast's gap plus independent normal noise of standard deviation `noise_sd`."""
    perfect = np.asarray(perfect, dtype="float64")
    return perfect + noise_sd * rng.standard_normal(len(perfect))


def book_point(trades: pd.DataFrame, gap: np.ndarray, costs: dict[str, tuple[float, float]]) -> dict[str, float]:
    """
    The cross-section book traded on `gap`: its mean daily rank IC and its mean P&L per cohort.

    Args:
        trades: one row per straddle with signal_date, premium, half_spread, gross and
                hedge_cost (the hedge cost at 1 bp per hedge trade)
        gap:    forecast log vol minus implied log vol for each trade; NaN = no position
        costs:  {level: (share of the quoted half-spread paid, bps per hedge trade)}

    Returns:
        {"rank_ic": ..., level: mean P&L per cohort in % of premium, ...}. The rank IC is
        against the long straddle's return (gross / premium). Days on which the book
        holds nothing are not cohorts.
    """
    dates = trades["signal_date"].to_numpy()
    weights = positions(dates, gap, "cross_section")
    invested = pd.Series(np.abs(weights)).groupby(dates).sum() > 0
    realised = (trades["gross"] / trades["premium"]).to_numpy()
    out = {"rank_ic": float(rank_ic(dates, gap, realised).mean())}
    for level, (fraction, hedge_bps) in costs.items():
        cohort = cohort_pnl(trades.assign(hedge_cost=hedge_bps * trades["hedge_cost"]), weights, fraction)
        out[level] = 100.0 * float(cohort[invested.reindex(cohort.index).to_numpy()].mean())
    return out


def skill_path(trades: pd.DataFrame, gaps: dict[str, np.ndarray], costs: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """One row per gap in `gaps`: its rank IC and the book's mean P&L at each cost level."""
    return pd.DataFrame({name: book_point(trades, gap, costs) for name, gap in gaps.items()}).T[["rank_ic", *costs]]


def break_even(rank_ics, pnl) -> float | None:
    """
    The lowest rank IC at which the P&L reaches zero.

    Points are sorted by rank IC and the first crossing from below is interpolated
    linearly. If the lowest point already covers its costs, its rank IC is returned;
    if no point does, None.
    """
    order = np.argsort(np.asarray(rank_ics, dtype="float64"))
    ic, value = np.asarray(rank_ics, dtype="float64")[order], np.asarray(pnl, dtype="float64")[order]
    if value[0] >= 0:
        return float(ic[0])
    for k in range(1, len(ic)):
        if value[k] >= 0:
            return float(ic[k - 1] + (ic[k] - ic[k - 1]) * (0.0 - value[k - 1]) / (value[k] - value[k - 1]))
    return None
