"""
What the V7 tests can and cannot see, from forecasts that are already saved.

    1. The smallest gain the 28 development folds detect, for the comparisons of the
       21-day earnings probe (runs/probe_earnings/predictions.parquet), next to the
       floor a kept idea has to reach.
    2. How often the three-fold rule of the second holdout passes, by applying it to
       every run of three consecutive development folds of the V6 run: on the two
       stated claims (the chance of confirming a development-sized effect), on the
       network against its anchor (a known null), and on every pair with its mean
       difference taken out (the chance of passing when nothing is there).

No new forecast is made here.

Usage:
    python scripts/power_table.py --predictions-dir runs/liquid_core_v6/outputs/predictions
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.evaluation.power import minimum_detectable_gain, outcome_rates, triple_outcomes
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.evaluation.verdict import gain_and_error, gain_floor
from volregime.portfolio.backtest_io import load_predictions
from volregime.utils import ledger

FAMILY = 6
DETECTION = [                                   # (label, candidate, reference) in the 21-day earnings probe
    ("implied vol over HAR", "har_iv", "har"),
    ("level constant", "har_iv+static", "har_iv"),
    ("earnings flags, price-only model", "har_earn", "har"),
    ("earnings flags on top of implied vol", "har_iv_earn+static", "har_iv+static"),
]
CLAIMS = [                                      # (label, candidate, reference) in the V6 run
    ("G1 anchor vs level-adjusted HAR-RV", "har_iv_adj", "har_rv_adj"),
    ("G2 level constant on HAR + implied vol", "har_iv_adj", "har_iv"),
    ("known null: network vs its anchor", "rv_pred", "har_iv_adj"),
]


def detection_table(preds: pd.DataFrame) -> pd.DataFrame:
    target, dates = preds["target_rv"].to_numpy(), preds["date"].to_numpy()
    loss = lambda name: per_sample_qlike(preds[name].to_numpy(), target)
    rows = {}
    for label, candidate, reference in DETECTION:
        gain, se, p = gain_and_error(loss(candidate), loss(reference), dates)
        rows[label] = {"gain": gain, "se": se, "p": p, "detectable": minimum_detectable_gain(se),
                       "detectable_corrected": minimum_detectable_gain(se, alpha=0.05 / FAMILY)}
    return pd.DataFrame(rows).T


def rule_table(preds: pd.DataFrame) -> pd.DataFrame:
    target = preds["target_rv"].to_numpy()
    loss = lambda name: per_sample_qlike(preds[name].to_numpy(), target)
    rows = {}
    for label, candidate, reference in CLAIMS:
        for centred in (False, True):
            runs = triple_outcomes(loss(candidate), loss(reference), preds["date"].to_numpy(), preds["fold"].to_numpy(), centred=centred)
            rows[f"{label}{' (mean difference removed)' if centred else ''}"] = {
                "runs": len(runs), "mean_gain": runs["gain"].mean(), **outcome_rates(runs)}
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(description="Detectable gains and pass rates of the three-fold rule")
    parser.add_argument("--predictions-dir", required=True, help="The V6 run's predictions folder")
    parser.add_argument("--probe-predictions", default=str(ROOT / "runs" / "probe_earnings" / "predictions.parquet"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "v7"))
    args = parser.parse_args()

    detection = detection_table(pd.read_parquet(args.probe_predictions))
    floor = gain_floor(detection.loc["implied vol over HAR", "gain"])
    rule = rule_table(load_predictions(args.predictions_dir, with_baselines=True).dropna(subset=[c for _, c, r in CLAIMS] + ["har_rv_adj", "har_iv"]))

    print("== Gains at 21 days and the smallest gain 28 folds detect with 80% power ==")
    print(detection.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"Floor for a kept idea at 21 days (5% of implied vol's gain): {floor:.4f}")
    print("\n== The three-fold rule on every run of three consecutive development folds ==")
    print(rule.to_string(float_format=lambda v: f"{v:.3f}"))

    report = {
        "note": "gain = reference QLIKE minus candidate QLIKE, averaged per day. detectable = gain found with 80% power by a "
                "two-sided 5% test; detectable_corrected uses 5%/6. Rule rates are shares of the runs of three consecutive folds; "
                "the runs overlap, so the shares are rough.",
        "floor_21d": floor,
        "detection_21d": json.loads(detection.to_json(orient="index")),
        "three_fold_rule": json.loads(rule.to_json(orient="index")),
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "power.json", "w") as f:
        json.dump(report, f, indent=2)
    ledger.record(out_dir / "ledger.json", {
        "name": "power_table", "hypothesis": "setup",
        "what": "Detectable gains at 21 days and pass rates of the three-fold rule, from saved forecasts (no new forecast).",
        "numbers": {"floor_21d": floor},
    })
    print(f"\nSaved: {out_dir}/power.json")


if __name__ == "__main__":
    main()
