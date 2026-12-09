"""
Make the V6 figure set from the files a run saved.

    outputs/predictions/   (walk-forward run)   fold_stability, forecast_calibration, correction_size
    outputs/explain/       (scripts/explain.py) anchor_weights, gate_table, surface_attribution,
                                                patch_importance, context_importance, input_block_effect
    outputs/backtest/      (scripts/backtest.py) equity_curve, rolling_performance

A figure whose inputs are missing is skipped and reported, never drawn from another run's numbers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..portfolio.backtest_io import load_predictions
from . import figures as F

logger = logging.getLogger(__name__)

FORECAST_FIGURES = ("fold_stability", "forecast_calibration", "correction_size")
EXPLAIN_FIGURES = ("anchor_weights", "gate_table", "surface_attribution", "patch_importance",
                   "context_importance", "input_block_effect")
BACKTEST_FIGURES = ("equity_curve", "rolling_performance")
FIGURES = FORECAST_FIGURES + EXPLAIN_FIGURES + BACKTEST_FIGURES


def explained_fold(run_dir: str | Path, fold: int | None = None) -> int:
    """The fold whose explanations are drawn: the one named, else the last one explained."""
    explain_dir = Path(run_dir) / "outputs" / "explain"
    if fold is not None:
        if not (explain_dir / f"fold_{fold}" / "summary.json").exists():
            raise FileNotFoundError(f"{explain_dir / f'fold_{fold}'} has no explanations: run scripts/explain.py --fold {fold}")
        return fold
    folds = sorted(int(p.parent.name.split("_")[1]) for p in explain_dir.glob("fold_*/summary.json"))
    if not folds:
        raise FileNotFoundError(f"No explained fold under {explain_dir}: run scripts/explain.py first")
    return folds[-1]


def _forecast_figures(run_dir: Path) -> dict:
    preds = load_predictions(run_dir / "outputs" / "predictions", with_baselines=True)
    table = F.per_fold_table(preds)
    # like for like: HAR-RV at the QLIKE level when the run saved it (fitted on logs it sits low in variance terms)
    reference, label = ("har_rv_adj", "HAR-RV (level-adjusted)") if "har_rv_adj" in preds else ("har_rv", "HAR-RV")
    return {
        "fold_stability": F.fold_stability(table),
        "forecast_calibration": F.forecast_calibration(
            {"Model": preds["rv_pred"].to_numpy(), label: preds[reference].to_numpy()}, preds["target_rv"].to_numpy()),
        "correction_size": F.correction_size(table, anchor_sd=float(preds["rv_anchor"].std())),
    }


def _explain_figures(run_dir: Path, data_cfg: dict, fold: int | None) -> dict:
    explain_dir = run_dir / "outputs" / "explain"
    fold = explained_fold(run_dir, fold)
    folder = explain_dir / f"fold_{fold}"
    summary = json.loads((folder / "summary.json").read_text())
    days = [int(d) for d in data_cfg["surface"]["maturity_buckets"]]
    moneyness = (float(data_cfg["moneyness"]["min"]), float(data_cfg["moneyness"]["max"]))
    window = summary["window"]
    where = f"Fold {fold} (test {window['test_start']} to {window['test_end']})"
    figures = {
        "anchor_weights": F.anchor_weights(pd.read_csv(explain_dir / "anchor_by_fold.csv")),
        "gate_table": F.gate_heatmap(pd.read_csv(folder / "gate_table.csv", index_col=0),
                                     note=f"{where}, mean of {summary['members']} members; rows sum to 1"),
        "surface_attribution": F.surface_attribution(np.load(folder / "surface_heatmap.npy"), days, moneyness),
        "patch_importance": F.patch_importance(np.load(folder / "patch_importance.npy"),
                                               np.load(folder / "attention_rollout.npy"), days, moneyness),
        "context_importance": F.context_importance(json.loads((folder / "shap_importance.json").read_text())["grouped"]),
        "input_block_effect": F.input_block_effect(pd.read_csv(folder / "input_block_effect.csv"),
                                                   correction_mean_abs=summary["scale"]["correction_mean_abs"]),
    }
    for name in ("surface_attribution", "context_importance", "input_block_effect"):
        ax = figures[name].axes[0]
        ax.set_title(f"{where}\n{ax.get_title(loc='left')}", loc="left", fontsize=9, color=F.INK_2)
    return figures


def _backtest_figures(run_dir: Path) -> dict:
    equity = pd.read_csv(run_dir / "outputs" / "backtest" / "equity_curve.csv")
    return {"equity_curve": F.equity_curve(equity), "rolling_performance": F.rolling_performance(equity)}


def make_figures(run_dir: str | Path, out_dir: str | Path, data_cfg: dict,
                 fold: int | None = None) -> tuple[dict[str, list[Path]], dict[str, str]]:
    """
    Write every figure whose inputs the run has.

    Returns (written, skipped): the files of each figure, and for each figure that could
    not be made the reason (its inputs are missing).
    """
    run_dir = Path(run_dir)
    groups = (
        (FORECAST_FIGURES, "predictions", lambda: _forecast_figures(run_dir)),
        (EXPLAIN_FIGURES, "explain", lambda: _explain_figures(run_dir, data_cfg, fold)),
        (BACKTEST_FIGURES, "backtest", lambda: _backtest_figures(run_dir)),
    )
    written, skipped = {}, {}
    for names, folder, build in groups:
        try:
            figures = build()
        except FileNotFoundError as exc:
            for name in names:
                skipped[name] = f"outputs/{folder} is incomplete: {exc}"
            logger.warning("Skipping %s: %s", ", ".join(names), exc)
            continue
        for name in names:
            written[name] = F.save(figures[name], out_dir, name)
            plt.close(figures[name])
    return written, skipped
