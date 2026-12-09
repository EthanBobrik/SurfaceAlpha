"""
The second holdout: what is claimed, on which days, how it is scored, and the lock.

Three 63-day folds after the first holdout have never been scored. They are run
once, on claims and code frozen beforehand (runs/v7/preregistration.json):

    G1  the anchor (HAR + 30-day implied vol + level constant) has lower QLIKE than
        level-adjusted HAR
    G2  the anchor has lower QLIKE with its level constant than without it

Both are linear models at the 21-day horizon, refit per fold on every earlier row.
Nothing is claimed for the network or for trading.

    later_windows   the folds: back-to-back windows after a given day
    score_claim     the three-fold rule (evaluation/power.triple_outcomes) on the folds given
    pass_rates      how often that rule passes on development folds, as they are and with
                    the effect removed: what a pass is worth
    hash_file, hash_files, changed_files, hash_table
                    the lock: the run refuses to start if the frozen code or the
                    development inputs differ from what was frozen
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from volregime.data.surface_factors import TRAILING_RV_COLUMNS
from volregime.evaluation.power import outcome_rates, triple_outcomes
from volregime.evaluation.stat_tests import per_sample_qlike

HORIZON = 21
LAGS = HORIZON - 1
MODELS = {"har": list(TRAILING_RV_COLUMNS), "har_iv": list(TRAILING_RV_COLUMNS) + ["log_iv21"]}
STATIC = ["har", "har_iv"]
CLAIMS = {
    "G1": {"candidate": "har_iv+static", "reference": "har+static",
           "says": "HAR + 30-day implied vol + level constant has lower QLIKE than HAR + level constant."},
    "G2": {"candidate": "har_iv+static", "reference": "har_iv",
           "says": "HAR + 30-day implied vol has lower QLIKE with its level constant than without it."},
}


def later_windows(dates, after, test_size: int, first_fold: int, count: int) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """
    `count` back-to-back test windows of `test_size` trading days, the first starting on the first day after `after`.

    Args:
        dates: the trading days that have data

    Returns:
        [(fold, first day, last day)], folds numbered from `first_fold`
    """
    days = np.sort(np.unique(np.asarray(dates, dtype="datetime64[ns]")))
    days = days[days > np.datetime64(pd.Timestamp(after))]
    need = test_size * count
    if len(days) < need:
        raise ValueError(f"{count} folds need {need} trading days after {pd.Timestamp(after).date()}; the data have {len(days)}.")
    return [(first_fold + k, pd.Timestamp(days[k * test_size]), pd.Timestamp(days[(k + 1) * test_size - 1])) for k in range(count)]


def _losses(preds: pd.DataFrame, candidate: str, reference: str, target: str):
    truth = preds[target].to_numpy()
    return per_sample_qlike(preds[candidate].to_numpy(), truth), per_sample_qlike(preds[reference].to_numpy(), truth)


def score_claim(preds: pd.DataFrame, candidate: str, reference: str, lags: int = LAGS, target: str = "target_rv") -> dict:
    """
    The holdout rule on all the folds in `preds`, taken as one run.

    Returns:
        gain (reference QLIKE minus candidate QLIKE, per day), dm_stat (negative = candidate
        better), critical_value (fixed-b), folds_better, outcome, and the fold-mean QLIKE of both sides
    """
    loss_c, loss_r = _losses(preds, candidate, reference, target)
    fold = preds["fold"].to_numpy()
    folds = [int(f) for f in np.sort(np.unique(fold))]
    run = triple_outcomes(loss_c, loss_r, preds["date"].to_numpy(), fold, size=len(folds), lags=lags).iloc[0]
    return {
        "candidate": candidate, "reference": reference, "folds": folds, "rows": int(len(preds)),
        "days": int(preds["date"].nunique()),
        "qlike_candidate": float(pd.Series(loss_c).groupby(fold).mean().mean()),
        "qlike_reference": float(pd.Series(loss_r).groupby(fold).mean().mean()),
        "gain": float(run["gain"]), "dm_stat": float(run["dm_stat"]), "critical_value": float(run["critical_value"]),
        "folds_better": f"{int(run['folds_better'])}/{len(folds)}", "outcome": str(run["outcome"]),
    }


def pass_rates(preds: pd.DataFrame, candidate: str, reference: str, size: int = 3, lags: int = LAGS, target: str = "target_rv") -> dict:
    """
    How often the rule passes on every run of `size` consecutive folds.

    Returns:
        runs, as_is (rates with the comparison as it is: the chance of confirming an effect
        of this size) and if_no_effect (rates with the mean difference removed: the chance of
        passing by luck)
    """
    loss_c, loss_r = _losses(preds, candidate, reference, target)
    args = (loss_c, loss_r, preds["date"].to_numpy(), preds["fold"].to_numpy())
    as_is = triple_outcomes(*args, size=size, lags=lags)
    return {"runs": int(len(as_is)), "as_is": outcome_rates(as_is),
            "if_no_effect": outcome_rates(triple_outcomes(*args, size=size, lags=lags, centred=True))}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    """sha256 of a file's bytes, read a piece at a time (the raw option files are hundreds of MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1 << 22), b""):
            digest.update(piece)
    return digest.hexdigest()


def hash_files(root: Path, relative_paths: list[str]) -> dict[str, str]:
    """sha256 of each file, keyed by its path under `root`."""
    return {name: hash_file(Path(root) / name) for name in relative_paths}


def changed_files(frozen: dict[str, str], root: Path) -> list[str]:
    """The frozen files that are missing or no longer have the frozen content."""
    out = []
    for name, digest in frozen.items():
        path = Path(root) / name
        if not path.exists() or hash_file(path) != digest:
            out.append(name)
    return out


def hash_table(table: pd.DataFrame, keys=("date", "symbol")) -> str:
    """sha256 of a table's values (to 10 decimals), whatever order its rows are in."""
    ordered = table.sort_values(list(keys)).reset_index(drop=True)
    numbers = ordered.select_dtypes("number").columns
    ordered[numbers] = ordered[numbers].round(10)                 # dates and text are written as they are
    return _sha256(ordered.to_csv(index=False).encode())
