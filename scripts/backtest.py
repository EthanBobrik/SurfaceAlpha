"""
Backtest entry point.

Loads per-fold prediction parquets from outputs/predictions/,
loads OHLCV + VIX data, and runs BacktestEngine.

Usage:
    python scripts/backtest.py
    python scripts/backtest.py --predictions-dir outputs/predictions
    python scripts/backtest.py --output ./runs/backtest_v1
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.utils.config import get_project_root, load_config
from volregime.portfolio.backtest_engine import BacktestEngine
from volregime.portfolio.backtest_io import load_predictions, load_ohlcv, load_vix


def main():
    parser = argparse.ArgumentParser(description="SurfaceAlpha backtest")
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--vix",    default=None,
                        help="Path to VIX parquet (e.g. data/raw/underlying/^VIX.parquet)")
    parser.add_argument("--no-vix", action="store_true",
                        help="Ignore VIX entirely (reproduces runs made before VIX was wired in)")
    parser.add_argument("--output", default=None)
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s | %(message)s",
    )
    logger = logging.getLogger("backtest")

    # config
    project_root = get_project_root()
    cfg = load_config()

    # load predictions
    pred_dir = Path(args.predictions_dir) if args.predictions_dir else project_root / 'outputs' / 'predictions'
    try:
        preds_df = load_predictions(pred_dir)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)
    logger.info('Loaded %d prediction rows for %d folds', len(preds_df), preds_df['fold'].nunique())

    # load OHLCV for all active symbols (SPY is always added for macro regime signals)
    raw_dir = Path(cfg['paths']['raw_dir'])
    ohlcv_dict = load_ohlcv(raw_dir, cfg.get('active_symbols_list', ['SPY']))
    if not ohlcv_dict:
        logger.error("No OHLCV files loaded — check raw_dir: %s", raw_dir)
        sys.exit(1)
    logger.info("Loaded OHLCV for %d symbols: %s", len(ohlcv_dict), sorted(ohlcv_dict))

    # VIX: explicit file, raw/underlying/^VIX.parquet, else the vix column of market_state.parquet
    vix_series = None if args.no_vix else load_vix(raw_dir, args.vix)
    if vix_series is None:
        logger.warning("Running WITHOUT VIX: no VIX regime override and the circuit breaker cannot fire")
    else:
        logger.info("VIX loaded: %d rows", len(vix_series))

    # run backtest
    output_dir = args.output or str(project_root)
    engine = BacktestEngine(cfg, output_dir=output_dir)
    result = engine.run(preds_df, ohlcv_dict, vix_series)

    # print summary
    s = result.summary
    logger.info("\n── Backtest Summary ───────────────────────────────────────────")
    logger.info("  Annual Return:  %.2f%%", s.get("ann_return_pct", float("nan")))
    logger.info("  Annual Vol:     %.2f%%", s.get("ann_vol_pct", float("nan")))
    logger.info("  Sharpe:         %.3f", s.get("sharpe", float("nan")))
    logger.info("  Sortino:        %.3f", s.get("sortino", float("nan")))
    logger.info("  Max Drawdown:   %.2f%%", s.get("max_drawdown_pct", float("nan")))
    logger.info("  Calmar:         %.3f", s.get("calmar", float("nan")))
    logger.info("  Turnover (ann): %.1f", s.get("turnover_ann", float("nan")))
    logger.info("  Total Return:   %.2f%%", s.get("total_return_pct", float("nan")))

    bs = result.benchmark_summary
    if bs:
        logger.info("\n── Benchmark Comparison ───────────────────────────────────────")
        header = f"  {'strategy':<25}  {'AnnRet%':>8}  {'Sharpe':>8}  {'MaxDD%':>8}  {'Calmar':>8}"
        logger.info(header)
        logger.info("  " + "-" * (len(header) - 2))
        logger.info("  %-25s  %8.2f  %8.3f  %8.2f  %8.3f", "surfacealpha",
                    s.get("ann_return_pct", float("nan")),
                    s.get("sharpe", float("nan")),
                    s.get("max_drawdown_pct", float("nan")),
                    s.get("calmar", float("nan")))
        for bname, bm in bs.items():
            logger.info("  %-25s  %8.2f  %8.3f  %8.2f  %8.3f", bname,
                        bm.get("ann_return_pct", float("nan")),
                        bm.get("sharpe", float("nan")),
                        bm.get("max_drawdown_pct", float("nan")),
                        bm.get("calmar", float("nan")))

    logger.info("Outputs saved to %s", output_dir)

if __name__ == "__main__":
    main()

