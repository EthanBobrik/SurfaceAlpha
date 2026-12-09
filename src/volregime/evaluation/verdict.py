"""
The rules that decide whether a tested idea is kept.

They were fixed in runs/v7/preregistration.json before any V7 experiment was run,
so a result cannot choose its own bar.

Development folds, one test per hypothesis:

    KEPT          corrected p < 0.05 with the candidate better, the gain at least
                  the floor, and the gain still positive without the COVID fold and
                  in each half of the folds
    NO GAIN       even the 95% upper bound of the gain is below the floor
    INCONCLUSIVE  anything else

The gain is the reference's QLIKE minus the candidate's, averaged per day as the
panel Diebold-Mariano test does. The floor is a share of what implied vol itself
adds over HAR at the same horizon, so "kept" means a gain worth having, not only a
significant one. The number of folds won decides nothing: in V6 the network's null
result won 18 of 28 folds and the level shift, the largest gain, won 14.

The unseen data, run once:

    CONFIRMED      right sign and significant at the fixed-b critical value
    CONSISTENT     right sign and better in at least two of every three folds
    NOT CONFIRMED  anything else
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

from volregime.evaluation.stat_tests import diebold_mariano_panel, per_sample_qlike

KEPT, NO_GAIN, INCONCLUSIVE = "KEPT", "NO GAIN", "INCONCLUSIVE"
NOT_RUN = "NOT RUN"
CONFIRMED, CONSISTENT, NOT_CONFIRMED = "CONFIRMED", "CONSISTENT", "NOT CONFIRMED"
REVERSED = "REVERSED"
EWC_DF = 8                     # degrees of freedom of the blind test's cosine test (fold_test)
ALPHA = 0.05
Z_95 = 1.96


def holm_adjust(p_values: dict[str, float | None], family_size: int | None = None) -> dict[str, float]:
    """
    Holm step-down adjusted p-values.

    The family is fixed in advance: a hypothesis that was not tested (None) counts
    as p = 1, and `family_size` may be larger than the number of tests given.
    """
    m = len(p_values) if family_size is None else int(family_size)
    if m < len(p_values):
        raise ValueError(f"The family ({m}) cannot be smaller than the number of tests given ({len(p_values)}).")
    filled = {k: 1.0 if p is None else float(p) for k, p in p_values.items()}
    out, running = {}, 0.0
    for rank, name in enumerate(sorted(filled, key=filled.get)):
        running = max(running, min(1.0, (m - rank) * filled[name]))
        out[name] = running
    return out


def bonferroni(p_value: float, family_size: int) -> float:
    """The Bonferroni-corrected p-value. Never below Holm's, so a gate that uses it cannot be too lenient."""
    return min(1.0, float(p_value) * int(family_size))


def gain_and_error(losses_candidate, losses_reference, dates, h: int = 21) -> tuple[float, float, float]:
    """
    (gain, standard error, p-value) of a candidate against a reference.

    gain = mean over days of (reference loss - candidate loss), each day averaged
    over its symbols; positive means the candidate is better. The error and the
    p-value are those of the panel Diebold-Mariano test (HAC, h-1 lags).
    """
    candidate = np.asarray(losses_candidate, dtype=np.float64)
    reference = np.asarray(losses_reference, dtype=np.float64)
    daily = pd.Series(reference - candidate).groupby(pd.Index(pd.to_datetime(np.asarray(dates)))).mean()
    gain = float(daily.mean())
    stat, p = diebold_mariano_panel(candidate, reference, dates, h=h)
    se = abs(gain / stat) if stat != 0 else float("inf")
    return gain, se, float(p)


def gain_floor(implied_vol_gain: float, share: float = 0.05) -> float:
    """The smallest gain worth keeping: `share` of what implied vol adds over HAR at the same horizon."""
    if implied_vol_gain <= 0:
        raise ValueError("A floor needs implied vol to have improved on HAR; its gain here is not positive.")
    return share * float(implied_vol_gain)


def split_gains(per_fold_candidate: pd.Series, per_fold_reference: pd.Series, covid_fold: int | None) -> dict[str, float]:
    """Mean per-fold gain without the COVID fold, and in the first and second half of the folds (in fold order)."""
    gain = (per_fold_reference - per_fold_candidate).sort_index()
    half = len(gain) // 2
    without_covid = gain if covid_fold is None else gain.drop(index=covid_fold, errors="ignore")
    return {
        "ex_covid": float(without_covid.mean()),
        "first_half": float(gain.iloc[:half].mean()),
        "second_half": float(gain.iloc[half:].mean()),
    }


def development_verdict(gain: float, se: float, p_adjusted: float, floor: float,
                        ex_covid: float, first_half: float, second_half: float) -> str:
    """KEPT, NO GAIN or INCONCLUSIVE for one hypothesis on the development folds (rules in the module docstring)."""
    if gain + Z_95 * se < floor:
        return NO_GAIN
    if p_adjusted < ALPHA and gain >= floor and min(ex_covid, first_half, second_half) > 0:
        return KEPT
    return INCONCLUSIVE


def final_verdicts(primaries: dict[str, dict | None]) -> dict[str, dict]:
    """
    The verdict of every hypothesis once the whole family is in.

    Args:
        primaries: hypothesis -> its assessment (`assess`: gain, se, p, floor and the split gains),
                   or None for a hypothesis that was not run

    Returns:
        hypothesis -> the assessment with `p_holm` (Holm over the whole family, an untested
        hypothesis counting as p = 1) and the `verdict` that p-value gives
    """
    p_holm = holm_adjust({name: (None if row is None else row["p"]) for name, row in primaries.items()})
    out = {}
    for name, row in primaries.items():
        if row is None:
            out[name] = {"verdict": NOT_RUN, "p_holm": 1.0}
            continue
        verdict = development_verdict(row["gain"], row["se"], p_holm[name], row["floor"],
                                      row["ex_covid"], row["first_half"], row["second_half"])
        out[name] = {**row, "p_holm": p_holm[name], "verdict": verdict}
    return out


def fixed_b_critical_value(lags: int, n: int) -> float:
    """
    Two-sided 5% critical value for a HAC t-statistic when the lags are a real share of the sample.

    With 20 lags on 189 days the usual 1.96 rejects too often. Kiefer and Vogelsang
    (2005) give the Bartlett-kernel value as a cubic in b = bandwidth / sample size;
    the bandwidth of a `lags`-lag Newey-West estimate is lags + 1.
    """
    b = (int(lags) + 1) / int(n)
    return 1.9600 + 2.9694 * b + 0.4160 * b ** 2 - 0.5324 * b ** 3


def holdout_outcome(gain: float, dm_stat: float, folds_better: int, n_folds: int, critical_value: float) -> str:
    """CONFIRMED, CONSISTENT or NOT CONFIRMED for one claim on the unseen data (rules in the module docstring)."""
    if gain <= 0:
        return NOT_CONFIRMED
    if abs(dm_stat) > critical_value:
        return CONFIRMED
    return CONSISTENT if folds_better >= math.ceil(2 * n_folds / 3) else NOT_CONFIRMED


def fold_gains(losses_candidate, losses_reference, dates, folds) -> pd.Series:
    """Per fold: the mean over its days of (reference loss - candidate loss), each day averaged over its symbols first."""
    frame = pd.DataFrame({"d": np.asarray(losses_reference, dtype=np.float64) - np.asarray(losses_candidate, dtype=np.float64),
                          "date": pd.to_datetime(np.asarray(dates)), "fold": np.asarray(folds)})
    return frame.groupby(["fold", "date"])["d"].mean().groupby(level="fold").mean()


def fold_test(gains: pd.Series, df: int = EWC_DF) -> dict:
    """
    The blind test's statistic: the equal-weighted cosine (EWC) test of the per-fold gains against zero.

    Neighbouring 63-day folds are still correlated (about 0.15 for G1 on the development
    folds), and a plain t-test over them then rejects about 9% of the time at 5%. EWC
    (Lazarus, Lewis, Stock and Watson 2018) estimates the long-run variance from the first
    `df` cosine projections of the fold gains and compares t with Student's t on `df`
    degrees of freedom; it holds close to 5% there. Also returned: the mean without the fold
    of the largest and of the smallest gain, and in each half of the folds in fold order
    (split at K // 2, so with odd K the later half has the extra fold).
    """
    gains = pd.Series(gains, dtype="float64").sort_index()
    x, k = gains.to_numpy(), len(gains)
    if k <= df:
        raise ValueError(f"The cosine test needs more folds ({k}) than degrees of freedom ({df}).")
    steps = (np.arange(1, k + 1) - 0.5) / k
    projections = np.array([np.sqrt(2 / k) * np.cos(np.pi * j * steps) @ x for j in range(1, df + 1)])
    omega = float(np.mean(projections ** 2))
    t = float(np.sqrt(k) * x.mean() / np.sqrt(omega))
    half = k // 2
    return {"gain": float(x.mean()), "se": float(np.sqrt(omega / k)), "t": t, "df": int(df), "p": float(2 * stats.t.sf(abs(t), df)),
            "without_largest": float(gains.drop(index=gains.idxmax()).mean()),
            "without_smallest": float(gains.drop(index=gains.idxmin()).mean()),
            "first_half": float(gains.iloc[:half].mean()), "second_half": float(gains.iloc[half:].mean()),
            "folds": int(k), "folds_better": int((gains > 0).sum())}


def presample_outcome(gain: float, p_holm: float, without_largest: float, without_smallest: float,
                      first_half: float, second_half: float) -> str:
    """
    CONFIRMED, REVERSED or NOT CONFIRMED for one claim of the 1996-2007 blind test.

    CONFIRMED needs the candidate better on average, Holm p < 0.05, and the gain still
    positive without its best fold and in each half of the folds, so one stress fold
    cannot carry it. REVERSED is the mirror image.
    """
    if p_holm >= ALPHA:
        return NOT_CONFIRMED
    if gain > 0 and min(without_largest, first_half, second_half) > 0:
        return CONFIRMED
    if gain < 0 and max(without_smallest, first_half, second_half) < 0:
        return REVERSED
    return NOT_CONFIRMED


def presample_verdicts(gains_by_claim: dict[str, pd.Series]) -> dict[str, dict]:
    """fold_test of every claim, Holm over the claims, and each claim's presample_outcome."""
    tests = {name: fold_test(gains) for name, gains in gains_by_claim.items()}
    p_holm = holm_adjust({name: row["p"] for name, row in tests.items()})
    out = {}
    for name, row in tests.items():
        keep = {k: row[k] for k in ("gain", "without_largest", "without_smallest", "first_half", "second_half")}
        out[name] = {**row, "p_holm": p_holm[name], "outcome": presample_outcome(**keep, p_holm=p_holm[name])}
    return out


def assess(preds: pd.DataFrame, candidate: str, reference: str, floor: float, covid_fold: int | None,
           family_size: int = 6, target: str = "target_rv") -> dict:
    """
    Everything the development verdict needs for one comparison, from out-of-sample forecasts.

    Args:
        preds: one row per (date, symbol) with `date`, `fold`, the target and both forecasts, all in log vol
        floor: the smallest gain worth keeping (gain_floor)

    Returns:
        fold-mean QLIKE of both sides, gain, se, p, p_bonferroni (p times the family),
        upper_bound (gain + 1.96 se), floor, the split gains, folds_better and `verdict`.
        The verdict uses the Bonferroni value, so it can only be stricter than the final
        Holm one; a KEPT here stays KEPT.
    """
    truth, fold = preds[target].to_numpy(), preds["fold"].to_numpy()
    loss_c = per_sample_qlike(preds[candidate].to_numpy(), truth)
    loss_r = per_sample_qlike(preds[reference].to_numpy(), truth)
    gain, se, p = gain_and_error(loss_c, loss_r, preds["date"].to_numpy())
    per_fold_c, per_fold_r = pd.Series(loss_c).groupby(fold).mean(), pd.Series(loss_r).groupby(fold).mean()
    splits = split_gains(per_fold_c, per_fold_r, covid_fold)
    p_corrected = bonferroni(p, family_size)
    return {
        "qlike_candidate": float(per_fold_c.mean()), "qlike_reference": float(per_fold_r.mean()),
        "gain": gain, "se": se, "p": p, "p_bonferroni": p_corrected, "upper_bound": gain + Z_95 * se, "floor": float(floor),
        **splits, "folds_better": f"{int((per_fold_c < per_fold_r).sum())}/{len(per_fold_c)}",
        "verdict": development_verdict(gain, se, p_corrected, floor, **splits),
    }
