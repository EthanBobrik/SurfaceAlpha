"""
V7, hypotheses H1 and H2: at a 5-day horizon, do earnings flags or the shape of the
surface improve the linear forecast?

At 21 days the 30-day implied vol is the market's own answer to the question asked,
and nothing tried on top of it helped. No option quotes "the next 5 days" as
directly, so the same inputs are tested again at that horizon. The rules were fixed
in runs/v7/preregistration.json before this script existed:

    reference   HAR + 30-day implied vol + level constant, refit at the horizon
    H1          + earnings flags (data/earnings.py, flags for the next `horizon` days)
    H2          + term slope, skew and butterfly
    verdict     evaluation/verdict.py: KEPT, NO GAIN or INCONCLUSIVE

Each comparison uses the rows where all of its own inputs exist. Models are refit
per fold on rows ending `horizon`+1 days before the test window. The one allowed
refinement of H1 (a level constant per earnings group) is decided on windows before
the first development fold. Samples after the development window never load
(probe_surface_factors.build_panel).

The 5-day target is computed from each symbol's daily returns with the sample
builder's formula (data/targets.forward_log_rv). At the stored horizon the script
checks that this reproduces the stored target and then uses the stored one, so
`--horizon 21 --check` reproduces scripts/probe_earnings.py.

Usage:
    python scripts/probe_horizons.py --folds-dir runs/liquid_core_v6/outputs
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

from probe_earnings import add_earnings_flags
from probe_improvements import COVID_DAY, MIN_TRAIN_DAYS, _fold_mean_qlike, _records, _show, earlier_windows, score_table, walk_forward
from probe_surface_factors import build_panel, load_test_windows
from volregime.data.earnings import EARNINGS_COLUMNS
from volregime.data.surface_factors import TRAILING_RV_COLUMNS
from volregime.data.targets import forward_log_rv
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.evaluation.verdict import assess, gain_and_error, gain_floor
from volregime.portfolio.backtest_io import load_ohlcv
from volregime.utils import ledger
from volregime.utils.config import load_config

HAR = TRAILING_RV_COLUMNS
IV = ["log_iv21"]
SHAPE = ["term_slope", "skew", "fly"]
FAMILY = 6
EARNINGS_FILE = ROOT / "runs" / "probe_earnings" / "earnings_dates.parquet"
HYPOTHESES = {
    "H1": {
        "question": "Do earnings flags improve the forecast?",
        "models": {"har": HAR, "har_earn": HAR + EARNINGS_COLUMNS, "har_iv": HAR + IV, "har_iv_earn": HAR + IV + EARNINGS_COLUMNS},
        "candidate": "har_iv_earn", "reference": "har_iv", "group": "earn_next",
        "also": [("har_earn", "har")],                                   # descriptive: flags on a price-only model
    },
    "H2": {
        "question": "Does the shape of the surface improve the forecast?",
        "models": {"har": HAR, "har_iv": HAR + IV, "har_iv_shape": HAR + IV + SHAPE, "har_iv_skewfly": HAR + IV + ["skew", "fly"]},
        "candidate": "har_iv_shape", "reference": "har_iv", "group": None,
        "also": [("har_iv_skewfly", "har_iv")],                          # descriptive: the part the 2026 source can build
    },
}


def with_horizon_target(panel: pd.DataFrame, returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Replace `target_rv` with the `horizon`-day target, each symbol from its own daily returns [date, symbol, log_return]."""
    parts = []
    for symbol, rows in returns.groupby("symbol"):
        r = rows.sort_values("date").set_index("date")["log_return"]
        parts.append(forward_log_rv(r, horizon).rename("target_rv").rename_axis("date").reset_index().assign(symbol=symbol))
    target = pd.concat(parts, ignore_index=True)
    return panel.drop(columns="target_rv").merge(target, on=["date", "symbol"], how="left")


def complete_rows(panel: pd.DataFrame, models: dict[str, list[str]]) -> pd.DataFrame:
    """The rows where every input of every model, and the target, exist: all models are scored on the same rows."""
    needed = sorted({c for feats in models.values() for c in feats}) + ["target_rv"]
    return panel.dropna(subset=needed)


def choose_level(preds: pd.DataFrame, model: str) -> str:
    """`<model>+group_static` if it has the lower fold-mean QLIKE on the windows before development (fold < 0), else `<model>+static`."""
    before = preds[preds["fold"] < 0]
    target, fold = before["target_rv"].to_numpy(), before["fold"].to_numpy()
    scores = {name: _fold_mean_qlike(before[name].to_numpy(), target, fold) for name in (f"{model}+static", f"{model}+group_static")}
    return min(scores, key=scores.get)


def described(assessment: dict) -> dict:
    """An assessment reported beside a test: its numbers without a verdict, which only the test itself has."""
    return {key: value for key, value in assessment.items() if key != "verdict"}


def run_hypothesis(name: str, spec: dict, panel: pd.DataFrame, earlier, development, horizon: int) -> tuple[pd.DataFrame, dict]:
    """
    Forecasts and the assessment of one hypothesis on the rows where its inputs exist.

    Args:
        spec: `question`, `models` (name -> inputs), `candidate`, `reference`, `group` (column for the
              level-constant refinement, or None) and `also` (descriptive (candidate, reference) pairs)
    """
    rows = complete_rows(panel, spec["models"]).reset_index(drop=True)
    group = {spec["candidate"]: spec["group"]} if spec["group"] else None
    preds = walk_forward(rows, earlier + development, horizon, feature_sets=spec["models"],
                         static_bases=list(spec["models"]), group_static=group)
    dev = preds[preds["fold"] >= 0].reset_index(drop=True)
    covid_fold = next((f for f, start, end in development if start <= COVID_DAY <= end), None)

    target, dates = dev["target_rv"].to_numpy(), dev["date"].to_numpy()
    loss = lambda column: per_sample_qlike(dev[column].to_numpy(), target)
    iv_gain, _, _ = gain_and_error(loss("har_iv"), loss("har"), dates)
    floor = gain_floor(iv_gain)

    reference = f"{spec['reference']}+static"
    primary = f"{spec['candidate']}+static"
    chosen = choose_level(preds, spec["candidate"]) if group else primary
    result = {
        "question": spec["question"], "horizon": horizon, "rows": int(len(dev)), "folds": int(dev["fold"].nunique()),
        "rows_earlier": int((preds["fold"] < 0).sum()), "implied_vol_gain_over_har": iv_gain, "floor": floor,
        "candidate": chosen, "reference": reference,
        "primary": assess(dev, chosen, reference, floor, covid_fold, FAMILY),
        "descriptive": {f"{c}+static vs {r}+static": described(assess(dev, f"{c}+static", f"{r}+static", floor, covid_fold, FAMILY))
                        for c, r in spec["also"]},
    }
    if group:
        result["level_choice"] = {"chosen_on_earlier_windows": chosen,
                                  "single_constant": described(assess(dev, primary, reference, floor, covid_fold, FAMILY))}
    models = sorted({f"{m}+static" for m in spec["models"]} | {chosen})
    table, _ = score_table(dev, models, reference, covid_fold)
    result["table"] = _records(table)
    _show(f"{name} at {horizon} days: {len(dev):,} rows, {dev['fold'].nunique()} folds. Reference: {reference}", table)
    return preds, result


def summarise(name: str, result: dict) -> None:
    """Print the deciding numbers of one hypothesis, then its descriptive rows."""
    primary = result["primary"]
    print(f"{name}: {result['candidate']} vs {result['reference']}: gain {primary['gain']:.4f} (se {primary['se']:.4f}, "
          f"p {primary['p']:.4f}, corrected {primary['p_bonferroni']:.4f}), floor {result['floor']:.4f}, "
          f"upper bound {primary['upper_bound']:.4f}, ex-COVID {primary['ex_covid']:.4f}, halves {primary['first_half']:.4f} / "
          f"{primary['second_half']:.4f}, folds {primary['folds_better']} -> {primary['verdict']}")
    for label, row in result["descriptive"].items():
        print(f"   descriptive  {label}: gain {row['gain']:.4f} (se {row['se']:.4f}, p {row['p']:.4f}), folds {row['folds_better']}")


def to_ledger(name: str, result: dict, also_run: list[str] | None = None) -> None:
    """One ledger entry for the test of a hypothesis; the descriptive rows are listed as also run."""
    primary = result["primary"]
    ledger.record(ROOT / "runs" / "v7" / "ledger.json", {
        "name": f"{name}_h{result['horizon']}: {result['candidate']} vs {result['reference']}", "hypothesis": name,
        "what": f"{result['question']} Development folds, {result['horizon']}-day target, {result['rows']:,} rows.",
        "numbers": {k: primary[k] for k in ("gain", "se", "p", "p_bonferroni", "upper_bound", "floor", "folds_better")},
        "verdict": primary["verdict"],
        "also_run": list(result["descriptive"]) + list(also_run or []),
    })


NOTE = ("gain = reference QLIKE minus candidate QLIKE, averaged per day; positive = candidate better. "
        "verdict uses p times the family size (Bonferroni); the final Holm value can only be smaller.")


def load_base(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """
    The development samples and the daily returns their targets are built from.

    Returns:
        (panel with the stored target, returns [date, symbol, log_return],
         largest difference between the stored target and the one rebuilt from the returns)
    """
    panel = build_panel(config)
    returns = pd.read_parquet(Path(config["paths"]["canonical_dir"]) / "underlying_canonical.parquet",
                              columns=["date", "symbol", "log_return"])
    returns["date"] = pd.to_datetime(returns["date"])
    stored_horizon = int(config["data"]["targets"]["forward_horizon"])
    rebuilt = with_horizon_target(panel, returns, stored_horizon)["target_rv"]
    gap = float((rebuilt - panel["target_rv"]).abs().max())
    print(f"Target check at {stored_horizon} days: largest difference between the rebuilt and the stored target {gap:.2e}")
    if not gap < 1e-4:
        raise SystemExit("The rebuilt target does not match the stored one; stopping.")
    return panel, returns, gap


def at_horizon(config: dict, panel: pd.DataFrame, returns: pd.DataFrame, horizon: int, earnings_file) -> pd.DataFrame:
    """The panel with the `horizon`-day target and the earnings flags for that horizon."""
    if horizon != int(config["data"]["targets"]["forward_horizon"]):
        panel = with_horizon_target(panel, returns, horizon)
    bars = load_ohlcv(config["paths"]["raw_dir"], sorted(panel["symbol"].unique()))
    return add_earnings_flags(panel, bars, pd.read_parquet(earnings_file), horizon)


def windows_before(panel: pd.DataFrame, development: list, horizon: int) -> list:
    """Back-to-back test windows before the first development fold, the same length as it."""
    dates = np.unique(panel["date"].to_numpy())
    first_start, first_end = development[0][1], development[0][2]
    test_size = int(((dates >= np.datetime64(first_start)) & (dates <= np.datetime64(first_end))).sum())
    return earlier_windows(dates, first_start, test_size, horizon, MIN_TRAIN_DAYS)


def main():
    parser = argparse.ArgumentParser(description="V7 H1 and H2: earnings flags and surface shape at a shorter horizon")
    parser.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json (the development test windows)")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--earnings-file", default=str(EARNINGS_FILE))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--check", action="store_true", help="A reproduction run: nothing is written to the ledger")
    args = parser.parse_args()

    config = load_config()
    h = args.horizon
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "runs" / "v7" / f"probe_horizons_h{h}"

    print("Loading the samples ...")
    base, returns, gap = load_base(config)
    panel = at_horizon(config, base, returns, h, args.earnings_file)
    development = load_test_windows(Path(args.folds_dir))
    earlier = windows_before(panel, development, h)
    print(f"Horizon {h} days. Windows: {len(earlier)} earlier ({earlier[0][1].date()} -> {earlier[-1][2].date()}), "
          f"{len(development)} development ({development[0][1].date()} -> {development[-1][2].date()}); panel ends {panel['date'].max().date()}")

    report = {"horizon": h, "stored_horizon": int(config["data"]["targets"]["forward_horizon"]),
              "target_check_max_abs_diff": gap, "family_size": FAMILY, "note": NOTE, "hypotheses": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in HYPOTHESES:
        preds, result = run_hypothesis(name, HYPOTHESES[name], panel, earlier, development, h)
        report["hypotheses"][name] = result
        keep = ["date", "symbol", "fold", "target_rv"] + [c for c in preds.columns if c.startswith("har")]
        preds[keep].to_parquet(out_dir / f"predictions_{name}.parquet", index=False)
        summarise(name, result)
        if not args.check:
            refinement = [f"{HYPOTHESES[name]['candidate']}+static (single level constant)"] if HYPOTHESES[name]["group"] else []
            to_ledger(name, result, refinement)

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_dir}/report.json")


if __name__ == "__main__":
    main()
