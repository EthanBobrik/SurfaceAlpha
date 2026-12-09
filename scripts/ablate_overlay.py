"""
Overlay ablation: how much of the backtest result comes from the model's forecast?

Runs the SAME BacktestEngine and overlay config several times, changing only the
volatility forecast that sizes positions:

    model            the network's rv_pred (as in scripts/backtest.py)
    model_no_short   same, but the model-driven short gate can never fire
    har_rv           HAR-RV baseline forecast, no model anywhere
    har_iv           HAR + implied vol (har_iv_adj: at the QLIKE level = the V6 model's anchor)
    persistence      trailing 21-day RV, no model anywhere
    combo_all        equal-weight average of the model and every baseline
    regime_only      constant sigma_hat = sigma_target (rule-based regime sizing only)
    oracle           the true future RV (upper bound; not achievable)

Extra forecasts (for example the surface-factor probe's) can be added with
--extra-forecasts / --extra-columns. Every variant is then run on the rows the
extra file shares with the predictions, so the comparison stays like for like.

Up to V5, "no model anywhere" variants also neutralise the regime probabilities, so
the model-argmax short gate cannot fire. From V6 the regime in the prediction files is
the known rule-based one, and every variant keeps it.

Each variant is compared with the reference variant (default har_rv) using a
paired block bootstrap on daily returns. A model that cannot beat the same
overlay driven by HAR is not adding economic value.

Nothing under outputs/backtest is touched; results go to outputs/ablation.

Usage:
    python scripts/ablate_overlay.py --predictions-dir runs/x/outputs/predictions \
                                     --output-dir runs/x/outputs/ablation
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.utils.config import get_project_root, load_config
from volregime.portfolio.backtest_engine import BacktestEngine
from volregime.portfolio.backtest_io import (
    load_predictions, load_ohlcv, load_vix, baseline_columns,
)
from volregime.evaluation.stat_tests import block_bootstrap_sharpe_diff

P_COLS = [f"p_regime_{k}" for k in range(6)]
SUMMARY_KEYS = [
    "sharpe", "ann_return_pct", "ann_vol_pct", "max_drawdown_pct", "total_return_pct",
    "turnover_per_symbol_ann", "cost_drag_ann_pct", "avg_weight",
]


def _neutral_log_rv(cfg: dict) -> float:
    """log-RV input that makes the vol-target weight exactly 1 after calibration."""
    bt = cfg["backtest"]
    sigma_target = float(bt["vol_targeting"]["sigma_target"])
    target = np.log(sigma_target / np.sqrt(252.0 / 21.0))
    cal = bt.get("calibration", {})
    if cal.get("enabled", False):
        return float((target - float(cal["intercept"])) / float(cal["slope"]))
    return float(target)


def add_extra_forecasts(preds: pd.DataFrame, path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Inner-join extra log-RV forecast columns ([date, symbol, <columns>]) onto the predictions."""
    extra = pd.read_parquet(path, columns=["date", "symbol"] + columns)
    extra["date"] = pd.to_datetime(extra["date"])
    clash = [c for c in columns if c in preds.columns]
    if clash:
        raise ValueError(f"Extra forecast columns already exist in the predictions: {clash}")
    merged = preds.merge(extra.drop_duplicates(["date", "symbol"]), on=["date", "symbol"], how="inner")
    return merged.dropna(subset=columns).reset_index(drop=True)


def build_variants(preds: pd.DataFrame, cfg: dict,
                   extra_columns: list[str] | None = None) -> dict[str, tuple[np.ndarray, bool]]:
    """
    variant name -> (log-RV forecast array, keep the regime probabilities of the predictions file?)

    Up to V5 the regime probabilities are a model output, so variants without the model drop
    them. From V6 they are the known rule-based regime (prediction files then carry gate_*
    columns): an input every forecast may use, so every variant keeps them and the variants
    differ in the volatility forecast alone. model_no_short still switches the short gate off.
    """
    regime_is_input = "gate_0" in preds.columns
    bl = [c for c in baseline_columns(preds) if c not in (extra_columns or [])]
    variants: dict[str, tuple[np.ndarray, bool]] = {
        "model": (preds["rv_pred"].values, True),
        "model_no_short": (preds["rv_pred"].values, False),
    }
    for name in ("har_rv", "har_rv_adj", "har_iv", "har_iv_adj", "persistence"):
        if name in bl:
            variants[name] = (preds[name].values, regime_is_input)
    distinct = [c for c in baseline_columns(preds, distinct=True) if c in bl]     # each forecast once
    if distinct:
        variants["combo_all"] = (preds[["rv_pred"] + distinct].mean(axis=1).values, True)
    for name in extra_columns or []:
        variants[name] = (preds[name].values, regime_is_input)
    variants["regime_only"] = (np.full(len(preds), _neutral_log_rv(cfg)), regime_is_input)
    variants["oracle"] = (preds["target_rv"].values, regime_is_input)
    return variants


def main():
    parser = argparse.ArgumentParser(description="SurfaceAlpha overlay ablation")
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--vix", default=None, help="Path to a VIX parquet (optional)")
    parser.add_argument("--no-vix", action="store_true")
    parser.add_argument("--lag-days", type=int, default=None,
                        help="Override backtest.execution.lag_days (default: config, i.e. 1)")
    parser.add_argument("--reference", default="har_rv",
                        help="Variant every other variant is bootstrapped against")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--extra-forecasts", default=None,
                        help="Parquet with [date, symbol, <log-RV forecast columns>] to add as variants")
    parser.add_argument("--extra-columns", nargs="*", default=[],
                        help="Columns of --extra-forecasts to run")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s | %(message)s")

    project_root = get_project_root()
    cfg = load_config()
    if args.lag_days is not None:
        cfg["backtest"].setdefault("execution", {})["lag_days"] = args.lag_days

    pred_dir = Path(args.predictions_dir) if args.predictions_dir else project_root / "outputs" / "predictions"
    out_dir = Path(args.output_dir) if args.output_dir else pred_dir.parent / "ablation"

    preds = load_predictions(pred_dir, with_baselines=True)
    if args.extra_forecasts:
        n_before = len(preds)
        preds = add_extra_forecasts(preds, args.extra_forecasts, args.extra_columns)
        print(f"  extra forecasts {args.extra_columns}: {len(preds):,} of {n_before:,} prediction rows shared")
    raw_dir = Path(cfg["paths"]["raw_dir"])
    ohlcv = load_ohlcv(raw_dir, cfg.get("active_symbols_list", ["SPY"]))
    vix = None if args.no_vix else load_vix(raw_dir, args.vix)

    engine = BacktestEngine(cfg, output_dir=str(out_dir))
    base_cols = ["date", "symbol"] + [c for c in ("tail_prob",) if c in preds.columns]

    rows, daily = [], {}
    benchmarks = {}
    for name, (log_rv, keep_probs) in build_variants(preds, cfg, args.extra_columns).items():
        frame = preds[base_cols + P_COLS].copy()
        frame["rv_pred"] = log_rv
        if not keep_probs:
            frame[P_COLS] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # argmax = bull_quiet: short gate never fires
        res = engine.run(frame, ohlcv, vix, save_outputs=False)
        daily[name] = res.equity_curve["strategy_ret"]
        rows.append({"variant": name, **{k: res.summary.get(k) for k in SUMMARY_KEYS}})
        benchmarks = res.benchmark_summary
        print(f"  ran {name:<16} Sharpe {res.summary['sharpe']:.3f}")

    table = pd.DataFrame(rows).set_index("variant")
    if args.reference not in daily:
        raise SystemExit(f"Reference variant {args.reference!r} was not run")

    ref = daily[args.reference]
    tests = {}
    for name, series in daily.items():
        if name == args.reference:
            continue
        both = pd.concat([series, ref], axis=1, join="inner").dropna()
        tests[name] = block_bootstrap_sharpe_diff(
            both.iloc[:, 0].values, both.iloc[:, 1].values, n_boot=args.n_boot
        )
        table.loc[name, f"sharpe_minus_{args.reference}"] = tests[name]["diff"]
        table.loc[name, "ci_low"] = tests[name]["ci_low"]
        table.loc[name, "ci_high"] = tests[name]["ci_high"]
        table.loc[name, "p_value"] = tests[name]["p_value"]

    for bname, bm in benchmarks.items():
        table.loc[f"benchmark:{bname}", [k for k in SUMMARY_KEYS if k in bm]] = [
            bm[k] for k in SUMMARY_KEYS if k in bm
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "overlay_ablation.csv")
    report = {
        "predictions_dir": str(pred_dir),
        "n_rows": int(len(preds)),
        "n_days": int(len(ref)),
        "execution_lag_days": int(cfg["backtest"].get("execution", {}).get("lag_days", 1)),
        "vix_used": vix is not None,
        "reference": args.reference,
        "variants": json.loads(table.to_json(orient="index")),
        "bootstrap_vs_reference": tests,
    }
    with open(out_dir / "overlay_ablation.json", "w") as f:
        json.dump(report, f, indent=2)

    pd.set_option("display.width", 220)
    print()
    print(table.round(3).to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
