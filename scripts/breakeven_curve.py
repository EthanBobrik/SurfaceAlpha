"""
How much ranking skill does the straddle trade need to cover its costs?

Reads the trades of scripts/variance_premium_study.py and traces the long/short
book's P&L against the rank IC of the forecast it is traded on, along two paths
(portfolio/breakeven.py):

    blend   the V6 anchor's gap moved toward the perfect forecast's gap
    noise   the perfect forecast's gap plus noise

and reports the rank IC at which each path breaks even at each cost level. The
medium level is the primary one; the low level was added after the first run of the
straddle study and is shown for reference. No new forecast is made here.

Usage:
    python scripts/breakeven_curve.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from variance_premium_study import COSTS, FORECASTS
from volregime.portfolio.breakeven import blended_gap, book_point, break_even, noisy_gap, skill_path
from volregime.utils import ledger

SHARES = [round(s, 2) for s in np.arange(0.0, 1.0001, 0.05)]
NOISE_SDS = [5.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.0]   # in log-vol units, added to the perfect gap
SEEDS = 10
PRIMARY = "medium"


def noise_path(trades: pd.DataFrame, perfect: np.ndarray, sds: list[float], seeds: int) -> pd.DataFrame:
    """One row per noise level: rank IC and P&L averaged over `seeds` draws."""
    rows = {}
    for sd in sds:
        draws = [book_point(trades, noisy_gap(perfect, sd, np.random.default_rng(seed)), COSTS) for seed in range(seeds)]
        rows[f"noise_{sd:g}"] = pd.DataFrame(draws).mean().to_dict()
    return pd.DataFrame(rows).T[["rank_ic", *COSTS]]


def main():
    parser = argparse.ArgumentParser(description="Break-even ranking skill of the straddle book")
    parser.add_argument("--trades", default=str(ROOT / "runs" / "variance_premium" / "trades.parquet"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "v7"))
    args = parser.parse_args()

    trades = pd.read_parquet(args.trades)
    trades["hedge_cost"] = trades["hedge_cost_per_bp"]
    perfect, anchor = trades["gap_oracle"].to_numpy(), trades["gap_v6_anchor"].to_numpy()

    actual = skill_path(trades, {name: trades[f"gap_{name}"].to_numpy() for name in FORECASTS}, COSTS)
    blend = skill_path(trades, {f"blend_{s:g}": blended_gap(anchor, perfect, s) for s in SHARES}, COSTS)
    noise = noise_path(trades, perfect, NOISE_SDS, SEEDS)
    points = {name: {level: break_even(path["rank_ic"], path[level]) for level in COSTS}
              for name, path in (("blend", blend), ("noise", noise))}

    fmt = lambda v: f"{v:.3f}"
    print(f"Trades: {len(trades):,}. P&L is the mean per cohort in % of premium; rank IC is against the long straddle's return.")
    print("\n== The forecasts as they are ==\n" + actual.to_string(float_format=fmt))
    print("\n== Blend: anchor -> perfect ==\n" + blend.to_string(float_format=fmt))
    print("\n== Noise added to the perfect forecast ==\n" + noise.to_string(float_format=fmt))
    print("\n== Rank IC at which the book breaks even ==\n" + pd.DataFrame(points).to_string(float_format=fmt, na_rep="never"))

    report = {
        "trades": int(len(trades)), "primary_cost_level": PRIMARY,
        "costs": {level: {"share_of_half_spread": f, "hedge_bps": b} for level, (f, b) in COSTS.items()},
        "note": "P&L: mean per cohort in % of premium, cross-section book. rank_ic: mean daily rank correlation of the gap "
                "with the long straddle's return. break_even: lowest rank IC at which P&L reaches zero (null = never).",
        "forecasts": json.loads(actual.to_json(orient="index")),
        "blend": json.loads(blend.to_json(orient="index")),
        "noise": json.loads(noise.to_json(orient="index")),
        "break_even": points,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "breakeven.json", "w") as f:
        json.dump(report, f, indent=2)
    ledger.record(out_dir / "ledger.json", {
        "name": "breakeven_band", "hypothesis": "setup",
        "what": "Rank IC the straddle book needs to cover costs, from the existing trades (no new forecast).",
        "numbers": {"break_even": points, "anchor_rank_ic": float(actual.loc["v6_anchor", "rank_ic"])},
    })
    print(f"\nSaved: {out_dir}/breakeven.json")


if __name__ == "__main__":
    main()
