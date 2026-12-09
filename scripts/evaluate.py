"""
Evaluation entry point.

Loads per-fold prediction parquets saved by scripts/train.py,
computes all forecast + classification metrics, runs DM tests,
and writes a comparison CSV + JSON report.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --predictions-dir outputs/predictions
    python scripts/evaluate.py --fold 2   # single fold
"""

import argparse
import json 
import logging 
import sys
from pathlib import Path

import numpy as np 
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from volregime.evaluation.forecast_metrics import (
    compute_vol_metrics, compute_classification_metrics, compute_per_regime_vol_metrics
)
from volregime.evaluation.stat_tests import (
    mincer_zarnowitz, diebold_mariano_panel, per_sample_qlike, per_sample_log_mse,
)

def main():
    parser = argparse.ArgumentParser(description="SurfaceAlpha evaluation")
    parser.add_argument("--predictions-dir", default=None,
                        help="Directory containing fold_*_test_preds.parquet files")
    parser.add_argument("--output-dir", default=None,
                        help="Where to save the evaluation report")
    parser.add_argument("--fold", type=int, default=None,
                        help="Evaluate a single fold (default: all folds)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s | %(message)s",
    )
    logger = logging.getLogger("evaluate")

    # locate prediction files
    pred_dir = Path(args.predictions_dir) if args.predictions_dir else ROOT / 'outputs' / 'predictions'
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / 'outputs' / 'evaluation'
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob("fold_*_test_preds.parquet"))
    if not pred_files:
        logger.error("No prediction files found in %s", pred_dir)
        sys.exit(1)
    
    if args.fold is not None:
        pred_files = [f for f in pred_files if f"fold_{args.fold}_" in f.name]
        if not pred_files:
            logger.error("No predictions found for fold %d", args.fold)
            sys.exit(1)

    # load and concat all folds
    dfs = []
    for p in pred_files:
        df = pd.read_parquet(p)
        fold_idx = int(p.stem.split('_')[1])
        df['fold'] = fold_idx
        dfs.append(df)
        logger.info('Loaded fold %d: %d rows', fold_idx, len(df))
    
    all_preds = pd.concat(dfs, ignore_index=True)
    logger.info('Total predictions: %d rows across %d folds', len(all_preds), len(dfs))

    # From V6 the regime is an input of the model (prediction files then carry gate_* columns),
    # so there is no regime prediction to score.
    regime_is_input = any(c.startswith('gate_') for c in all_preds.columns)
    if regime_is_input:
        logger.info('The regime is a model input in these predictions: regime accuracy is not reported.')

    # per fold metrics
    fold_rows = []
    for fold_idx, fold_df in all_preds.groupby('fold'):
        vol_m = compute_vol_metrics(
            fold_df['rv_pred'].values, fold_df['target_rv'].values
        )
        clf_m = compute_classification_metrics(
            fold_df['tail_prob'].values,
            fold_df['target_tail'].values,
            fold_df[[c for c in fold_df.columns if c.startswith('p_regime_')]].values,
            fold_df['target_regime'].values,
        ) if 'tail_prob' in fold_df.columns else {}
        if regime_is_input:
            clf_m = {name: v for name, v in clf_m.items() if 'regime' not in name}

        row = {"fold": fold_idx, **{f"vol_{k}": v for k, v in vol_m.items()}, **{f"clf_{k}": v for k,v in clf_m.items()}}
        fold_rows.append(row)
        logger.info(
            "Fold %d | QLIKE=%.4f | QL=%.4f | R2=%.4f | RegAcc=%.3f",
            fold_idx,
            vol_m.get("qlike", float("nan")),
            vol_m.get("ql",    float("nan")),
            vol_m.get("r2",    float("nan")),
            clf_m.get("regime_accuracy", float("nan")),
        )
    
    fold_df_out = pd.DataFrame(fold_rows)
    fold_df_out.to_csv(out_dir / "per_fold_metrics.csv", index = False)

    # aggregate across folds
    num_cols = fold_df_out.select_dtypes(include=np.number).columns.tolist()
    agg = {
        col: {'mean': fold_df_out[col].mean(), 'std': fold_df_out[col].std()} for col in num_cols if col != 'fold'
    }

    logger.info("\n-- Aggregate metrics ------------------------------")
    for col, vals in agg.items():
        logger.info("  %-40s  %.4f ± %.4f", col, vals["mean"], vals["std"])
    
    # mincer zarnowitz test (on full pooled set)
    mz = mincer_zarnowitz(
        np.exp(all_preds['rv_pred'].values),
        np.exp(all_preds['target_rv'].values)
    )
    # same regression in log-RV space (the space the model is trained in)
    mz_log = mincer_zarnowitz(all_preds['rv_pred'].values, all_preds['target_rv'].values)
    # The F-test null is "intercept=0 and slope=1". A small p-value REJECTS calibration.
    mz['calibrated'] = bool(mz['f_pvalue'] > 0.05)
    mz_log['calibrated'] = bool(mz_log['f_pvalue'] > 0.05)
    logger.info("\n-- Mincer-Zarnowitz (small F p-value = NOT calibrated) --")
    for label, m in (("raw RV", mz), ("log RV", mz_log)):
        logger.info("  %-7s intercept=%.4f  slope=%.4f  R2=%.4f  F-pval=%.4f  calibrated=%s",
                    label, m["intercept"], m["slope"], m["r2"], m["f_pvalue"], m["calibrated"])
    
    # per regime breakdown
    if 'target_regime' in all_preds.columns:
        per_regime = compute_per_regime_vol_metrics(
            all_preds['rv_pred'].values,
            all_preds['target_rv'].values,
            all_preds['target_regime'].values
        )
        regime_rows = [{'regime': r, **m} for r,m in per_regime.items()]
        pd.DataFrame(regime_rows).to_csv(out_dir / "per_regime_metrics.csv", index=False)

    # Baseline comparison
    baseline_metrics: dict = {}
    bl_files = sorted(pred_dir.glob("fold_*_baseline_preds.parquet"))
    if bl_files:
        bl_dfs = []
        for p in bl_files:
            fold_idx = int(p.stem.split('_')[1])
            df = pd.read_parquet(p)
            df['fold'] = fold_idx
            bl_dfs.append(df)
        all_bl = pd.concat(bl_dfs, ignore_index=True)

        bl_cols = [c for c in all_bl.columns if c not in ('date', 'symbol', 'target_rv', 'fold')]
        for bl_name in bl_cols:
            fold_rows = []
            for fold_idx, fdf in all_bl.groupby('fold'):
                valid = fdf[bl_name].notna()
                if valid.sum() < 5:
                    continue
                m = compute_vol_metrics(fdf.loc[valid, bl_name].values,
                                        fdf.loc[valid, 'target_rv'].values)
                fold_rows.append(m)
            if fold_rows:
                agg_bl = pd.DataFrame(fold_rows)
                baseline_metrics[bl_name] = {
                    col: {'mean': float(agg_bl[col].mean()), 'std': float(agg_bl[col].std())}
                    for col in agg_bl.columns
                }

        logger.info("\n-- Model vs Baseline (mean across folds) ---------")
        header = f"  {'model':<22}  {'QLIKE':>8}  {'QL':>8}  {'MAPE':>8}  {'R2':>8}"
        logger.info(header)
        logger.info("  " + "-" * (len(header) - 2))
        logger.info("  %-22s  %8.4f  %8.4f  %8.4f  %8.4f", "surfacealpha",
                    agg.get('vol_qlike', {}).get('mean', float('nan')),
                    agg.get('vol_ql', {}).get('mean', float('nan')),
                    agg.get('vol_mape', {}).get('mean', float('nan')),
                    agg.get('vol_r2', {}).get('mean', float('nan')))
        for bl_name, m in baseline_metrics.items():
            logger.info("  %-22s  %8.4f  %8.4f  %8.4f  %8.4f", bl_name,
                        m.get('qlike', {}).get('mean', float('nan')),
                        m.get('ql', {}).get('mean', float('nan')),
                        m.get('mape', {}).get('mean', float('nan')),
                        m.get('r2', {}).get('mean', float('nan')))

    # Significance: panel Diebold-Mariano (loss differential averaged per date, HAC with
    # h-1 lags for the overlapping 21-day targets). Negative stat = model has the lower loss.
    dm_tests: dict = {}
    if bl_files:
        merged = all_preds.merge(
            all_bl.drop(columns=['target_rv'], errors='ignore'), on=['date', 'symbol', 'fold'], how='inner'
        )
        logger.info("\n-- Diebold-Mariano: model vs baseline -------------")
        for bl_name in bl_cols:
            ok = merged[bl_name].notna()
            t = merged.loc[ok, 'target_rv'].values
            dm_tests[bl_name] = {}
            for loss_name, fn in (('qlike', per_sample_qlike), ('log_mse', per_sample_log_mse)):
                stat, pval = diebold_mariano_panel(
                    fn(merged.loc[ok, 'rv_pred'].values, t), fn(merged.loc[ok, bl_name].values, t),
                    merged.loc[ok, 'date'].values,
                )
                dm_tests[bl_name][loss_name] = {
                    'dm_stat': round(stat, 4), 'p_value': round(pval, 6),
                    'model_better': bool(stat < 0 and pval < 0.05),
                    'baseline_better': bool(stat > 0 and pval < 0.05),
                }
            logger.info("  %-22s  qlike DM=%+.2f (p=%.3f)   log-MSE DM=%+.2f (p=%.3f)", bl_name,
                        dm_tests[bl_name]['qlike']['dm_stat'], dm_tests[bl_name]['qlike']['p_value'],
                        dm_tests[bl_name]['log_mse']['dm_stat'], dm_tests[bl_name]['log_mse']['p_value'])

    # save full report
    report = {
        'n_folds': len(dfs),
        'n_samples': len(all_preds),
        'regime_is_input': bool(regime_is_input),
        'aggregate': {k: {'mean': v['mean'], 'std': v['std']} for k, v in agg.items()},
        'mincer_zarnowitz': mz,
        'mincer_zarnowitz_log': mz_log,
        'baseline_metrics': baseline_metrics,
        'dm_tests_model_vs_baseline': dm_tests,
    }
    with open(out_dir / 'evaluation_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)

    logger.info('Evaluation report saved to %s', out_dir)

if __name__ == "__main__":
    main()
