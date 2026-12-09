"""
Compare short overlay strategies for bear_volatile regime.

Runs 5 variants of the backtest against V5 predictions and prints a summary table.

Variants:
    flat          — no short; bear_volatile position_size=0.0 (baseline)
    gate_40       — short -0.20, P(bear_volatile) >= 0.40 gate (current default)
    gate_25       — short -0.20, P(bear_volatile) >= 0.25 gate (more permissive)
    model_argmax  — short when model's top prediction is bear_volatile
    tail_hedge    — continuous short driven by tail_prob output (no regime gate)

Usage:
    python scripts/compare_short_strategies.py
    python scripts/compare_short_strategies.py --predictions-dir runs/liquid_core_v5/outputs/predictions
    python scripts/compare_short_strategies.py --output runs/liquid_core_v5/outputs/short_comparison
"""

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.utils.config import get_project_root, load_config
from volregime.portfolio.backtest_engine import BacktestEngine

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger("compare_short")


VARIANTS = {
    "flat": {
        "backtest": {
            "vol_targeting": {"w_min": 0.0},
            "regime_rules": {"bear_volatile": {"position_size": 0.0}},
            "short_overlay": {"model_prob_gate": 0.40, "use_model_argmax": False},
            "tail_hedge": {"enabled": False},
        }
    },
    "gate_40": {
        "backtest": {
            "vol_targeting": {"w_min": -0.5},
            "regime_rules": {"bear_volatile": {"position_size": -0.20}},
            "short_overlay": {"model_prob_gate": 0.40, "use_model_argmax": False},
            "tail_hedge": {"enabled": False},
        }
    },
    "gate_25": {
        "backtest": {
            "vol_targeting": {"w_min": -0.5},
            "regime_rules": {"bear_volatile": {"position_size": -0.20}},
            "short_overlay": {"model_prob_gate": 0.25, "use_model_argmax": False},
            "tail_hedge": {"enabled": False},
        }
    },
    "model_argmax": {
        "backtest": {
            "vol_targeting": {"w_min": -0.5},
            "regime_rules": {"bear_volatile": {"position_size": -0.20}},
            "short_overlay": {"model_prob_gate": 0.40, "use_model_argmax": True},
            "tail_hedge": {"enabled": False},
        }
    },
    "tail_hedge": {
        "backtest": {
            "vol_targeting": {"w_min": -0.5},
            "regime_rules": {"bear_volatile": {"position_size": 0.0}},   # no regime-based short
            "short_overlay": {"model_prob_gate": 0.40, "use_model_argmax": False},
            "tail_hedge": {"enabled": True, "threshold": 0.50, "max_short": -0.30},
        }
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into a copy of base."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _load_ohlcv(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if 'date' in df.columns:
        df = df.set_index('date')
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df.sort_index()


def main():
    parser = argparse.ArgumentParser(description="Compare short overlay strategies")
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--output", default=None,
                        help="Directory for per-variant equity curves + summary JSON")
    args = parser.parse_args()

    project_root = get_project_root()
    base_cfg = load_config()

    pred_dir = (
        Path(args.predictions_dir)
        if args.predictions_dir
        else project_root / "runs" / "liquid_core_v5" / "outputs" / "predictions"
    )
    pred_files = sorted(pred_dir.glob("fold_*_test_preds.parquet"))
    if not pred_files:
        print(f"ERROR: no prediction files in {pred_dir}")
        sys.exit(1)

    preds_df = pd.concat([pd.read_parquet(f) for f in pred_files], ignore_index=True)
    print(f"Loaded {len(preds_df)} prediction rows from {len(pred_files)} folds")

    raw_dir = Path(base_cfg["paths"]["raw_dir"])
    active_symbols = base_cfg.get("active_symbols_list", ["SPY"])

    ohlcv_dict: dict[str, pd.DataFrame] = {}
    for sym in active_symbols:
        p = raw_dir / "underlying" / f"{sym}.parquet"
        if p.exists():
            ohlcv_dict[sym] = _load_ohlcv(p)
    if "SPY" not in ohlcv_dict:
        spy_p = raw_dir / "underlying" / "SPY.parquet"
        if spy_p.exists():
            ohlcv_dict["SPY"] = _load_ohlcv(spy_p)

    vix_series = None
    vix_p = raw_dir / "underlying" / "^VIX.parquet"
    if vix_p.exists():
        vix_df = pd.read_parquet(vix_p)
        if "date" in vix_df.columns:
            vix_df = vix_df.set_index("date")
        vix_df.index = pd.to_datetime(vix_df.index)
        vix_series = vix_df["close"].sort_index()

    out_dir = Path(args.output) if args.output else project_root / "runs" / "liquid_core_v5" / "outputs" / "short_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for variant_name, overrides in VARIANTS.items():
        print(f"\nRunning variant: {variant_name} ...", flush=True)
        cfg = _deep_merge(base_cfg, overrides)
        variant_out = out_dir / variant_name
        variant_out.mkdir(exist_ok=True)
        engine = BacktestEngine(cfg, output_dir=str(variant_out))
        result = engine.run(preds_df, ohlcv_dict, vix_series)
        results[variant_name] = result.summary

        # save equity curve per variant
        result.equity_curve.to_csv(variant_out / "outputs" / "backtest" / "equity_curve.csv")

    # print comparison table
    metrics = ["ann_return_pct", "sharpe", "sortino", "max_drawdown_pct", "calmar", "avg_weight"]
    header = f"{'variant':<16}" + "".join(f"{m:>16}" for m in metrics)
    print("\n" + "=" * len(header))
    print("SHORT STRATEGY COMPARISON — V5")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for vname, s in results.items():
        row = f"{vname:<16}" + "".join(f"{s.get(m, float('nan')):>16.3f}" for m in metrics)
        print(row)
    print("=" * len(header))

    # per-regime sharpe for bear_volatile
    print(f"\n{'variant':<16}  {'bear_vol Sharpe':>16}  {'bear_vol avg_w':>16}  {'bear_vol n':>12}")
    print("-" * 65)
    for vname, s in results.items():
        bv = s.get("per_regime", {}).get("bear_volatile", {})
        print(f"{vname:<16}  {bv.get('sharpe', float('nan')):>16.3f}  {bv.get('avg_weight', float('nan')):>16.4f}  {bv.get('n', 0):>12d}")

    with open(out_dir / "comparison_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull results saved -> {out_dir}/comparison_summary.json")


if __name__ == "__main__":
    main()
