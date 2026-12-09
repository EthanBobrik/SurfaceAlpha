"""
Training entry point.

Usage:
    python scripts/train.py                    # run all folds
    python scripts/train.py --fold 2           # run a single fold only
    python scripts/train.py --start-fold 2     # resume from fold 2 to end (reads fold 1's checkpoints
                                               # when training.warm_start is on)
    python scripts/train.py --output ./runs    # custom output directory

The holdout continues the same walk-forward past the configured folds, into its own folder that
holds a copy of the last development fold's checkpoints (the warm start), and runs once:
    python scripts/train.py --start-fold 28 --num-folds 99 --no-overwrite --output runs/<run>_holdout
(a test window that does not fit in the data is not a fold, so 99 means "every whole window left")
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/ 'src'))

from volregime.utils.config import load_config, get_project_root
from volregime.data.dataset import SurfaceAlphaDataset
from volregime.models.full_model import sync_model_dims
from volregime.training.walk_forward import WalkForwardOrchestrator

def main():
    parser = argparse.ArgumentParser(description="SurfaceAlpha walk-forward training")
    parser.add_argument("--fold",       type=int, default=None,
                        help="Run a single fold index (default: all folds)")
    parser.add_argument("--start-fold", type=int, default=None,
                        help="Resume from this fold index, running through all remaining folds")
    parser.add_argument("--num-folds", type=int, default=None,
                        help="Count this many folds instead of training.walk_forward.num_folds. "
                             "Earlier folds keep their dates; later ones follow on")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="Refuse to run if predictions of any fold to be run are already in the output folder")
    parser.add_argument("--output", type=str, default=None,
                        help="Output root directory (default: project root)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    logger = logging.getLogger("train")

    # load config
    project_root = get_project_root()
    cfg = load_config()
    if args.num_folds is not None:
        cfg['training']['walk_forward']['num_folds'] = args.num_folds

    # dataset
    sample_index = Path(cfg['paths']['processed_dir']) / 'sample_index.parquet'
    processed_dir = Path(cfg['paths']['processed_dir'])

    logger.info('Loading dataset from %s', sample_index)
    dataset = SurfaceAlphaDataset(sample_index, processed_dir)
    logger.info('Dataset: %d samples, %d symbols, dates %s -> %s', len(dataset), len(dataset.get_symbols()), dataset.get_dates()[0], dataset.get_dates()[-1])

    # the model's input sizes come from the data, not from the config
    if len(dataset) > 0:
        for name, (configured, observed) in sync_model_dims(cfg, dataset[0]).items():
            logger.warning("%s mismatch (config=%d, data=%d). Using data shape.", name, configured, observed)

    # walk-forward
    output_dir = args.output or str(project_root)
    orchestrator = WalkForwardOrchestrator(cfg, dataset, output_dir=output_dir)

    if args.fold is not None and args.start_fold is not None:
        logger.error("--fold and --start-fold are mutually exclusive")
        sys.exit(1)

    if args.no_overwrite:
        first = args.fold if args.fold is not None else (args.start_fold or 0)
        saved = orchestrator.saved_predictions(first, args.fold + 1 if args.fold is not None else None)
        if saved:
            logger.error("--no-overwrite: these folds have been run already, nothing was changed: %s",
                         ", ".join(p.name for p in saved))
            sys.exit(1)

    if args.fold is not None:
        specs = orchestrator.compute_fold_specs()
        if args.fold >= len(specs):
            logger.error("Fold %d does not exist (max=%d)", args.fold, len(specs) - 1)
            sys.exit(1)
        spec = specs[args.fold]
        logger.info("Running fold %d only: test %s -> %s", args.fold, spec.test_start, spec.test_end)
        results = orchestrator.run(start_fold=args.fold, end_fold=args.fold + 1)
    elif args.start_fold is not None:
        specs = orchestrator.compute_fold_specs()
        if args.start_fold >= len(specs):
            logger.error("--start-fold %d does not exist (max=%d)", args.start_fold, len(specs) - 1)
            sys.exit(1)
        logger.info("Resuming from fold %d", args.start_fold)
        results = orchestrator.run(start_fold=args.start_fold)
    else:
        results = orchestrator.run()

    logger.info('Training complete.')
    for r in results:
        logger.info(
            '   Fold %d | val_loss=%.4f | test_samples=%d | preds=%s',
            r['fold_idx'], r['best_val_loss'], r['n_test_samples'],
            r['predictions_path']
        )

if __name__ == "__main__":
    main()
