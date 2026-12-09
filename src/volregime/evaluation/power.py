"""
What the tests can and cannot see.

Two questions that should be answered before a result is read:

    How small a gain can the development folds detect?
        minimum_detectable_gain: the gain a two-sided test finds with the stated power,
        given the standard error of the comparison.

    How often does the three-fold holdout rule pass?
        triple_outcomes applies the rule of evaluation/verdict.py to every run of three
        consecutive development folds. On a comparison with a known effect that is the
        chance of confirming it; with the mean difference taken out (`centred`) it is
        the chance of passing when nothing is there.
"""

import numpy as np
import pandas as pd
from scipy import stats

from volregime.evaluation.stat_tests import diebold_mariano_panel
from volregime.evaluation.verdict import CONFIRMED, CONSISTENT, NOT_CONFIRMED, fixed_b_critical_value, holdout_outcome


def minimum_detectable_gain(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """The gain a two-sided test at level `alpha` detects with probability `power`, for a standard error `se`."""
    return float(se) * float(stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(power))


def triple_outcomes(losses_candidate, losses_reference, dates, folds, size: int = 3, lags: int = 20,
                    centred: bool = False) -> pd.DataFrame:
    """
    The holdout rule applied to every run of `size` consecutive folds.

    Args:
        losses_candidate, losses_reference: per-sample losses
        dates, folds: day and fold of each sample
        centred: subtract the overall mean loss difference first, so that on average
                 neither side is better (the rule's behaviour under no effect)

    Returns:
        One row per run: first_fold, gain (reference minus candidate, per day),
        dm_stat (negative = candidate better), folds_better, critical_value (fixed-b,
        for the run's number of days) and outcome.
    """
    candidate = np.asarray(losses_candidate, dtype="float64")
    reference = np.asarray(losses_reference, dtype="float64")
    dates, folds = np.asarray(dates), np.asarray(folds)
    if centred:
        candidate = candidate - (candidate - reference).mean()
    numbers = np.sort(np.unique(folds))
    rows = []
    for k in range(len(numbers) - size + 1):
        run = numbers[k:k + size]
        keep = np.isin(folds, run)
        c, r, d, f = candidate[keep], reference[keep], dates[keep], folds[keep]
        daily = pd.Series(r - c).groupby(pd.Index(pd.to_datetime(d))).mean()
        stat, _ = diebold_mariano_panel(c, r, d, h=lags + 1)
        per_fold = pd.DataFrame({"c": c, "r": r}).groupby(f).mean()
        better = int((per_fold["c"] < per_fold["r"]).sum())
        gain, critical = float(daily.mean()), fixed_b_critical_value(lags, len(daily))
        rows.append({"first_fold": int(run[0]), "gain": gain, "dm_stat": float(stat), "folds_better": better,
                     "critical_value": critical, "outcome": holdout_outcome(gain, stat, better, size, critical)})
    return pd.DataFrame(rows)


def outcome_rates(outcomes: pd.DataFrame) -> dict[str, float]:
    """Share of runs with each outcome."""
    counts = outcomes["outcome"].value_counts(normalize=True)
    return {name: float(counts.get(name, 0.0)) for name in (CONFIRMED, CONSISTENT, NOT_CONFIRMED)}
