"""
Forecast combination: does averaging the model with the baselines beat each of them?

Combinations are plain equal-weight averages in log-RV space. No weights are
fitted, so there is nothing to overfit and no look-ahead. Each "with model"
combination has a "without model" twin, which answers the question that matters:
does the network add information the cheap baselines do not already have?

Outputs (in --output-dir, default <predictions-dir>/../evaluation):
    combination_per_fold.csv   one row per (forecast, fold)
    combination_report.json    fold-mean / fold-median / pooled metrics + DM tests

Usage:
    python scripts/combine_forecasts.py --predictions-dir runs/x/outputs/predictions
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.evaluation.forecast_metrics import compute_vol_metrics
from volregime.evaluation.stat_tests import (
    diebold_mariano_panel, per_sample_qlike, per_sample_log_mse,
)
from volregime.portfolio.backtest_io import load_predictions, baseline_columns

MODEL = "rv_pred"
METRICS = ["qlike", "ql", "mape", "r2", "rmse"]


def add_combinations(df: pd.DataFrame, baselines: list[str]) -> dict[str, str | None]:
    """Add equal-weight combination columns. Returns {with_model_name: without_model_twin}."""
    twins: dict[str, str | None] = {}
    if baselines:
        df["combo_all"] = df[[MODEL] + baselines].mean(axis=1)
        df["combo_baselines"] = df[baselines].mean(axis=1)
        twins["combo_all"] = "combo_baselines"
    if "har_rv" in baselines:
        df["combo_model_har"] = df[[MODEL, "har_rv"]].mean(axis=1)
        twins["combo_model_har"] = "har_rv"
    if {"har_rv", "persistence"} <= set(baselines):
        df["combo_model_har_persistence"] = df[[MODEL, "har_rv", "persistence"]].mean(axis=1)
        df["combo_har_persistence"] = df[["har_rv", "persistence"]].mean(axis=1)
        twins["combo_model_har_persistence"] = "combo_har_persistence"
    return twins


def _dm(df: pd.DataFrame, a: str, b: str) -> dict:
    """Panel DM tests of forecast a against forecast b (negative stat = a is better)."""
    ok = df[a].notna() & df[b].notna()
    t = df.loc[ok, "target_rv"].values
    out = {}
    for loss_name, fn in (("qlike", per_sample_qlike), ("log_mse", per_sample_log_mse)):
        stat, p = diebold_mariano_panel(
            fn(df.loc[ok, a].values, t), fn(df.loc[ok, b].values, t), df.loc[ok, "date"].values
        )
        out[loss_name] = {
            "dm_stat": round(stat, 4), "p_value": round(p, 6),
            "a_better": bool(stat < 0 and p < 0.05), "b_better": bool(stat > 0 and p < 0.05),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="SurfaceAlpha forecast combination")
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    pred_dir = Path(args.predictions_dir) if args.predictions_dir else ROOT / "outputs" / "predictions"
    out_dir = Path(args.output_dir) if args.output_dir else pred_dir.parent / "evaluation"

    df = load_predictions(pred_dir, with_baselines=True)
    baselines = baseline_columns(df)
    twins = add_combinations(df, baseline_columns(df, distinct=True))   # each forecast once
    forecasts = [MODEL] + baselines + [c for c in df.columns if c.startswith("combo_")]

    fold_rows = []
    for name in forecasts:
        for fold, g in df.groupby("fold"):
            ok = g[name].notna()
            if ok.sum() < 5:
                continue
            m = compute_vol_metrics(g.loc[ok, name].values, g.loc[ok, "target_rv"].values)
            fold_rows.append({"forecast": name, "fold": int(fold), **m})
    per_fold = pd.DataFrame(fold_rows)

    summary = {}
    for name in forecasts:
        pf = per_fold[per_fold["forecast"] == name]
        ok = df[name].notna()
        pooled = compute_vol_metrics(df.loc[ok, name].values, df.loc[ok, "target_rv"].values)
        summary[name] = {
            "fold_mean": {k: float(pf[k].mean()) for k in METRICS},
            "fold_median": {k: float(pf[k].median()) for k in METRICS},
            "pooled": {k: float(pooled[k]) for k in METRICS},
            "n": int(ok.sum()),
        }

    dm_vs_har = {n: _dm(df, n, "har_rv") for n in forecasts if n != "har_rv"} if "har_rv" in baselines else {}
    dm_model_adds = {a: {"against": b, **_dm(df, a, b)} for a, b in twins.items() if b}

    out_dir.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out_dir / "combination_per_fold.csv", index=False)
    report = {
        "predictions_dir": str(pred_dir),
        "n_samples": int(len(df)),
        "n_folds": int(df["fold"].nunique()),
        "note": "qlike, ql (log-MSE), mape, rmse: lower is better. r2: higher is better.",
        "forecasts": summary,
        "dm_vs_har_rv": dm_vs_har,
        "dm_does_the_model_add": dm_model_adds,
    }
    with open(out_dir / "combination_report.json", "w") as f:
        json.dump(report, f, indent=2)

    table = pd.DataFrame({
        n: {
            "qlike": s["fold_mean"]["qlike"], "qlike_median": s["fold_median"]["qlike"],
            "log_mse": s["fold_mean"]["ql"], "r2": s["fold_mean"]["r2"], "r2_pooled": s["pooled"]["r2"],
            "DM_p_qlike_vs_har": dm_vs_har.get(n, {}).get("qlike", {}).get("p_value", np.nan),
            "DM_p_logmse_vs_har": dm_vs_har.get(n, {}).get("log_mse", {}).get("p_value", np.nan),
        } for n, s in summary.items()
    }).T
    pd.set_option("display.width", 220)
    print(table.round(4).to_string())
    print("\nDoes the model add to an ensemble that already has the baselines?")
    for a, r in dm_model_adds.items():
        print(f"  {a:<30} vs {r['against']:<24} qlike DM={r['qlike']['dm_stat']:+.2f} (p={r['qlike']['p_value']:.3f})"
              f"  log-MSE DM={r['log_mse']['dm_stat']:+.2f} (p={r['log_mse']['p_value']:.3f})")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
