"""
Is the network's tail head worth having?

The tail head outputs P(tail event) and is trained with a small weight next to the
vol forecast. This asks whether it ranks tail events any better than the vol
forecast itself does, on the development predictions. If it does not, the head is
redundant: it stays in the model only because the saved checkpoints contain it.

Usage:
    python scripts/tail_head_check.py --predictions-dir runs/liquid_core_v6/outputs/predictions
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.portfolio.backtest_io import load_predictions

COLUMNS = ["tail_prob", "rv_pred", "rv_anchor"]


def ranking_auc(preds: pd.DataFrame, columns: list[str], target: str = "target_tail") -> dict:
    """
    How well each column ranks the tail events: AUC averaged over folds, and pooled.

    Args:
        preds: one row per sample with `fold`, the 0/1 `target` and the score columns

    Returns:
        {column: {mean_per_fold, pooled, folds_above_first}, folds, folds_scored}.
        A fold needs both outcomes to be scored. folds_above_first counts the folds
        where a column's AUC is above the first column's.
    """
    per_fold = pd.DataFrame([{c: roc_auc_score(g[target], g[c]) for c in columns}
                             for _, g in preds.groupby("fold") if g[target].nunique() == 2])
    out = {"folds": int(preds["fold"].nunique()), "folds_scored": int(len(per_fold))}
    for c in columns:
        out[c] = {"mean_per_fold": float(per_fold[c].mean()), "pooled": float(roc_auc_score(preds[target], preds[c]))}
        if c != columns[0]:
            out[c]["folds_above_first"] = int((per_fold[c] > per_fold[columns[0]]).sum())
    return out


def main():
    parser = argparse.ArgumentParser(description="Does the tail head rank tail events better than the vol forecast?")
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--output", default=str(ROOT / "runs" / "v7" / "tail_head.json"))
    args = parser.parse_args()

    preds = load_predictions(args.predictions_dir)
    out = {"rows": int(len(preds)), "tail_event_rate": float(preds["target_tail"].mean()),
           "rank_correlation_tail_prob_rv_pred": float(preds[["tail_prob", "rv_pred"]].corr(method="spearman").iloc[0, 1]),
           "auc": ranking_auc(preds, COLUMNS)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    for c in COLUMNS:
        print(f"{c:>10}: AUC {out['auc'][c]['mean_per_fold']:.3f} per fold, {out['auc'][c]['pooled']:.3f} pooled")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
