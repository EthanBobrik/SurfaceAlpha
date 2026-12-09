"""
Write the V6 figure set of a run to figs/v6/ (PDF and PNG).

Usage:
    python scripts/make_figures.py --run-dir runs/liquid_core_v6
    python scripts/make_figures.py --run-dir runs/liquid_core_v6 --fold 20 --output-dir figs/v6_fold20

Needs the run's saved predictions, the explain outputs (scripts/explain.py) and the backtest
(scripts/backtest.py). Figures whose inputs are missing are skipped and listed. Nothing is
recomputed and no sample is read: the figures show what the run saved.

The figures (see src/volregime/viz/figures.py for what each one shows):
    fold_stability, forecast_calibration, correction_size        from outputs/predictions
    anchor_weights, gate_table, surface_attribution,
    patch_importance, context_importance, input_block_effect     from outputs/explain
    equity_curve, rolling_performance                            from outputs/backtest
"""

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from volregime.utils.config import get_project_root, load_config
from volregime.viz.run import make_figures

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("fontTools").setLevel(logging.WARNING)      # the PDF font subsetter is chatty at INFO
log = logging.getLogger("make_figures")


def main():
    p = argparse.ArgumentParser(description="Write the V6 figure set of a run")
    p.add_argument("--run-dir", type=str, default=None, help="Run folder (default: the project root)")
    p.add_argument("--output-dir", type=str, default=None, help="Default: <project root>/figs/v6")
    p.add_argument("--fold", type=int, default=None, help="Explained fold to draw (default: the last one explained)")
    args = p.parse_args()

    root = get_project_root()
    run_dir = Path(args.run_dir) if args.run_dir else root
    out_dir = Path(args.output_dir) if args.output_dir else root / "figs" / "v6"
    written, skipped = make_figures(run_dir, out_dir, load_config()["data"], fold=args.fold)

    for name, paths in written.items():
        log.info("%-22s %s", name, ", ".join(p.name for p in paths))
    for name, reason in skipped.items():
        log.warning("%-22s skipped: %s", name, reason)
    log.info("%d figures -> %s (%d skipped)", len(written), out_dir, len(skipped))
    if skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
