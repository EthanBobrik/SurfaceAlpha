"""
Explain a trained V6 run: what the anchor is, what the network adds to it, and which inputs it uses.

Usage:
    python scripts/explain.py --run-dir runs/liquid_core_v6              # the last trained fold
    python scripts/explain.py --run-dir runs/liquid_core_v6 --fold 20

The forecast is `anchor + correction` (see src/volregime/explain/pipeline.py). The script explains
the ensemble of ONE fold: SHAP's background and every baseline come from that fold's training
window, the explained rows from its test window. No value from other dates is used.

Written to <run-dir>/outputs/explain/ (or --output-dir):

    anchor_by_fold.csv     the anchor's weights in every fold
    gate_by_fold.csv       expert weights by regime in every fold (long form)
    fold_<k>/              the files listed in volregime.explain.pipeline.OUTPUT_FILES

Checkpoints trained before V6 (regime predicted by the model, no anchor) are refused: the
explanations of that model (regime importance, gating correlations, regime confusion) do not
apply to this one. Check out the commit a run was trained with to explain it.
"""

import argparse
import logging
from pathlib import Path

from volregime.data.dataset import SurfaceAlphaDataset
from volregime.explain.pipeline import across_folds, explain_fold, trained_folds
from volregime.models.full_model import sync_model_dims
from volregime.utils.config import get_project_root, load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("explain")


def parse_args():
    p = argparse.ArgumentParser(description="Explain a trained V6 run")
    p.add_argument("--run-dir", type=str, default=None,
                   help="Run folder holding outputs/checkpoints (default: the project root)")
    p.add_argument("--fold", type=int, default=None, help="Fold to explain (default: the last trained fold)")
    p.add_argument("--output-dir", type=str, default=None, help="Default: <run-dir>/outputs/explain")
    p.add_argument("--n-background", type=int, default=256, help="Training rows SHAP integrates over")
    p.add_argument("--n-explain", type=int, default=500, help="Test rows explained with SHAP")
    p.add_argument("--n-surface", type=int, default=256, help="Test rows used for the surface maps")
    p.add_argument("--n-shap-samples", type=int, default=200, help="Monte Carlo draws per explained row")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    run_dir = Path(args.run_dir) if args.run_dir else get_project_root()
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "outputs" / "explain"

    folds = trained_folds(run_dir)
    if not folds:
        raise FileNotFoundError(f"No fold checkpoints under {run_dir / 'outputs' / 'checkpoints'}. Train the run first.")
    fold = folds[-1] if args.fold is None else args.fold

    processed_dir = Path(cfg["paths"]["processed_dir"])
    dataset = SurfaceAlphaDataset(processed_dir / "sample_index.parquet", processed_dir)
    for name, (configured, observed) in sync_model_dims(cfg, dataset[0]).items():
        log.warning("%s mismatch (config=%d, data=%d). Using data shape.", name, configured, observed)

    out_dir.mkdir(parents=True, exist_ok=True)
    anchors, gates = across_folds(cfg, run_dir)
    anchors.to_csv(out_dir / "anchor_by_fold.csv", index=False)
    gates.to_csv(out_dir / "gate_by_fold.csv", index=False)
    log.info("Anchor weight on implied vol (log_iv21) across %d folds: %.2f to %.2f",
             len(anchors), anchors["log_iv21"].min(), anchors["log_iv21"].max())

    summary = explain_fold(cfg, dataset, run_dir, fold, out_dir / f"fold_{fold}",
                           n_background=args.n_background, n_explain=args.n_explain, n_surface=args.n_surface,
                           n_shap_samples=args.n_shap_samples, seed=args.seed)

    scale = summary["scale"]
    log.info("Fold %d, %d test rows: sd of the anchor forecast %.4f, sd of the correction %.4f (mean |correction| %.4f)",
             fold, scale["n_test_rows"], scale["anchor_sd"], scale["correction_sd"], scale["correction_mean_abs"])
    log.info("Change in the correction when one input is set to its training average:")
    for block, change in summary["input_block_effect"].items():
        log.info("  %-14s %.5f", block, change)
    log.info("SHAP additivity gap %.5f (sampling error; compare with mean |correction|)", summary["shap"]["mean_additivity_gap"])
    log.info("Outputs -> %s", out_dir)


if __name__ == "__main__":
    main()
