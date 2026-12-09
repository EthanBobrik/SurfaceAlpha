"""
Cheap probe: does the option surface add forecasting power beyond HAR?

Before spending GPU hours on a surface encoder, answer the question with models
that fit in seconds. The inputs are the "anchors" stored with every sample
(data/surface_factors.py): trailing realised-vol terms and a handful of classic
surface factors selected BY DELTA, so no spot price is involved:

    log_iv21     log of the 30-day at-the-money implied vol, in 21-day units (same units as the target)
    term_slope   log(91-day ATM IV / 30-day ATM IV)
    skew         (25-delta put IV - 25-delta call IV) / ATM IV, at 30 days
    fly          mean(25-delta put IV, 25-delta call IV) / ATM IV - 1, at 30 days

The models, compared on the same walk-forward test windows as the main model:

    har             OLS on trailing 5/21/63-day RV (logs) and |r_t|
    iv_carry        the implied vol itself as the forecast (nothing fitted)
    har_vix         HAR + log VIX              (market-wide implied vol only)
    har_iv          HAR + log_iv21             (the symbol's own ATM level)
    har_iv_shape    HAR + log_iv21 + term_slope + skew + fly + log VIX
    lgbm_all        LightGBM on all of the above (fixed hyper-parameters)

The rows are exactly the samples the network trains and tests on (same dates,
same targets). Every model is refit per fold on data that ends at least
`horizon`+1 trading days before the test window starts, so no training label
overlaps the test period.

If har_iv / har_iv_shape do not beat har here, a neural surface encoder is very
unlikely to. If they do, this is the bar the network has to clear.

Usage:
    python scripts/probe_surface_factors.py --folds-dir runs/liquid_core_v5/outputs \\
        --predictions-dir runs/liquid_core_v5/outputs/predictions
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.data.dataset import SurfaceAlphaDataset
from volregime.data.surface_factors import ANCHOR_COLUMNS, TRAILING_RV_COLUMNS
from volregime.evaluation.forecast_metrics import compute_vol_metrics
from volregime.evaluation.stat_tests import (
    diebold_mariano_panel, per_sample_qlike, per_sample_log_mse,
)
from volregime.utils.config import load_config

HAR = TRAILING_RV_COLUMNS
SHAPE = ["term_slope", "skew", "fly"]
FEATURE_SETS = {
    "har": HAR,
    "har_vix": HAR + ["log_vix"],
    "har_iv": HAR + ["log_iv21"],
    "har_iv_shape": HAR + ["log_iv21"] + SHAPE + ["log_vix"],
}
ALL_FEATURES = HAR + ["log_iv21"] + SHAPE + ["log_vix"]
METRICS = ["qlike", "ql", "r2"]
DEVELOPMENT_END = pd.Timestamp("2025-04-22")   # last test day of the last development fold; later samples belong to the holdouts


def build_panel(config: dict, end: pd.Timestamp | None = DEVELOPMENT_END) -> pd.DataFrame:
    """
    One row per sample: [date, symbol] + anchors + log_vix + target_rv.

    Samples dated after `end` are left out. The default is the end of the development
    window, so a probe cannot fit, scale or plot a holdout row by accident; only a
    holdout script passes a later date or None.
    """
    processed_dir = Path(config["paths"]["processed_dir"])
    dataset = SurfaceAlphaDataset(processed_dir / "sample_index.parquet", processed_dir)
    panel = dataset.index[["date", "symbol"]].copy()
    panel["date"] = pd.to_datetime(panel["date"])
    anchors = dataset.arrays("anchors").astype("float64")
    for i, name in enumerate(ANCHOR_COLUMNS):
        panel[name] = anchors[:, i]
    panel["log_vix"] = np.log(dataset.arrays("market_state")[:, 0].astype("float64"))   # feature 0 is the VIX level
    panel["target_rv"] = dataset.arrays("targets")[:, 0].astype("float64")
    if end is not None:
        panel = panel[panel["date"] <= end]
    return panel.sort_values(["date", "symbol"]).reset_index(drop=True)


def load_test_windows(folds_dir: Path) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    windows = []
    for path in folds_dir.glob("fold_*_summary.json"):
        info = json.loads(path.read_text())
        windows.append((int(info["fold_idx"]), pd.Timestamp(info["test_start"]), pd.Timestamp(info["test_end"])))
    return sorted(windows)


def walk_forward(panel: pd.DataFrame, windows, horizon: int) -> pd.DataFrame:
    """Refit every model per fold and return out-of-sample predictions."""
    import lightgbm as lgb

    dates = np.array(sorted(panel["date"].unique()))
    preds = []
    for fold, test_start, test_end in windows:
        first_test = int(np.searchsorted(dates, np.datetime64(test_start)))
        cutoff = dates[max(first_test - (horizon + 1), 0)]   # last usable training date (purged)
        train = panel[panel["date"] <= cutoff]
        test = panel[(panel["date"] >= test_start) & (panel["date"] <= test_end)].copy()
        if len(train) < 500 or test.empty:
            continue
        test["fold"] = fold
        for name, feats in FEATURE_SETS.items():
            test[name] = LinearRegression().fit(train[feats], train["target_rv"]).predict(test[feats])
        test["iv_carry"] = test["log_iv21"]
        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1,
            n_jobs=1,   # torch is loaded by the volregime imports; two OpenMP runtimes segfault when both go multi-threaded
        )
        test["lgbm_all"] = model.fit(train[ALL_FEATURES], train["target_rv"]).predict(test[ALL_FEATURES])
        preds.append(test)
    return pd.concat(preds, ignore_index=True)


def summarise(preds: pd.DataFrame, models: list[str], reference: str = "har") -> dict:
    out = {}
    t = preds["target_rv"].values
    for name in models:
        per_fold = pd.DataFrame([
            compute_vol_metrics(g[name].values, g["target_rv"].values) for _, g in preds.groupby("fold")
        ])
        pooled = compute_vol_metrics(preds[name].values, t)
        entry = {
            "fold_mean": {k: float(per_fold[k].mean()) for k in METRICS},
            "pooled": {k: float(pooled[k]) for k in METRICS},
            "folds_better_than_reference_qlike": None,
        }
        if name != reference:
            ref_fold = np.array([
                compute_vol_metrics(g[reference].values, g["target_rv"].values)["qlike"]
                for _, g in preds.groupby("fold")
            ])
            entry["folds_better_than_reference_qlike"] = f"{int((per_fold['qlike'].values < ref_fold).sum())}/{len(ref_fold)}"
            for loss_name, fn in (("qlike", per_sample_qlike), ("log_mse", per_sample_log_mse)):
                stat, p = diebold_mariano_panel(fn(preds[name].values, t), fn(preds[reference].values, t),
                                                preds["date"].values)
                entry[f"dm_vs_{reference}_{loss_name}"] = {"dm_stat": round(stat, 3), "p_value": round(p, 5)}
        out[name] = entry
    return out


def _table(summary: dict, reference: str = "har") -> pd.DataFrame:
    rows = {}
    for name, s in summary.items():
        rows[name] = {
            "qlike": s["fold_mean"]["qlike"], "log_mse": s["fold_mean"]["ql"], "r2": s["fold_mean"]["r2"],
            "r2_pooled": s["pooled"]["r2"],
            "folds_won": s["folds_better_than_reference_qlike"] or "",
            "DM_p_qlike": s.get(f"dm_vs_{reference}_qlike", {}).get("p_value", np.nan),
            "DM_p_logmse": s.get(f"dm_vs_{reference}_log_mse", {}).get("p_value", np.nan),
        }
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(description="Surface-factor probe")
    parser.add_argument("--folds-dir", default=None,
                        help="Folder with fold_*_summary.json (defines the test windows)")
    parser.add_argument("--predictions-dir", default=None,
                        help="Optional: model predictions to compare on the rows they share")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config()
    horizon = int(config["data"]["targets"]["forward_horizon"])
    folds_dir = Path(args.folds_dir) if args.folds_dir else ROOT / "outputs"
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "runs" / "probe_surface_factors"

    print("Loading the samples ...")
    panel = build_panel(config)
    n_all = len(panel)
    panel = panel.dropna(subset=ALL_FEATURES + ["target_rv"])
    print(f"Panel: {len(panel):,} complete rows of {n_all:,} ({panel['symbol'].nunique()} symbols, "
          f"{panel['date'].min().date()} -> {panel['date'].max().date()})")

    preds = walk_forward(panel, load_test_windows(folds_dir), horizon)
    models = list(FEATURE_SETS) + ["iv_carry", "lgbm_all"]
    report = {
        "horizon": horizon,
        "n_test_rows": int(len(preds)),
        "n_folds": int(preds["fold"].nunique()),
        "symbols": sorted(preds["symbol"].unique().tolist()),
        "note": "qlike and ql (log-MSE): lower is better. DM stats are against 'har'; negative = better than HAR.",
        "all_rows": summarise(preds, models),
    }

    pd.set_option("display.width", 200)
    print(f"\n== All test rows: {len(preds):,} rows, {preds['fold'].nunique()} folds ==")
    print(_table(report["all_rows"]).to_string(float_format=lambda v: f"{v:.4f}"))

    if args.predictions_dir:
        from volregime.portfolio.backtest_io import load_predictions
        model_preds = load_predictions(args.predictions_dir, with_baselines=True)
        keep = ["date", "symbol", "rv_pred"] + [c for c in ("har_rv", "persistence") if c in model_preds.columns]
        shared = preds.merge(
            model_preds[keep].rename(columns={"rv_pred": "network", "har_rv": "pipeline_har",
                                              "persistence": "pipeline_persistence"}),
            on=["date", "symbol"], how="inner",
        )
        extra = [c for c in ("network", "pipeline_har", "pipeline_persistence") if c in shared.columns]
        report["rows_shared_with_network"] = {"n": int(len(shared)), **summarise(shared, models + extra)}
        print(f"\n== Rows shared with the network's predictions: {len(shared):,} ==")
        print(_table({k: v for k, v in report["rows_shared_with_network"].items() if k != "n"})
              .to_string(float_format=lambda v: f"{v:.4f}"))

    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_dir / "probe_panel.parquet", index=False)
    preds.to_parquet(out_dir / "probe_predictions.parquet", index=False)
    with open(out_dir / "probe_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
