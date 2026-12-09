"""
V7, before the second holdout: do the two option sources give the same implied vol?

Development data come from one options source; the unseen 2026 data can only come
from another, which lists a few expiries a day. A forecast that reads implied vol
would see a jump in its main input if the two disagreed. So one development quarter
(the last development fold) is fetched from the second source and compared:

    log_iv21 from the second source
    log_iv21 from the first source, cut down to the expiries the second one lists
    (one per band: data/linear_panel.one_expiry_per_band)

both built by data/linear_panel.implied_vol. The pre-registered rule
(runs/v7/preregistration.json): the mean difference must be within 0.03 in logs.
If it is not, implied vol has to be recomputed from prices for both periods.

Only ticker symbols and dates are sent to the second source, and only development
dates are asked for.

Usage:
    python scripts/bridge_check.py --folds-dir runs/liquid_core_v6/outputs
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_surface_factors import DEVELOPMENT_END, load_test_windows
from volregime.data.dolt_days import fetch_chain_days, head_commit
from volregime.data.linear_panel import EXPIRY_BANDS, implied_vol, one_expiry_per_band
from volregime.utils import ledger
from volregime.utils.config import load_config

NOT_IN_SECOND_SOURCE = ("QQQ", "IWM")
TOLERANCE = 0.03


def expiry_pattern(chain: pd.DataFrame) -> dict:
    """How many expiries a source lists per symbol-day, how far out they are, and how many rows a day has."""
    dte = (pd.to_datetime(chain["expiration"]) - pd.to_datetime(chain["date"])).dt.days
    per_day = chain.assign(dte=dte).groupby(["act_symbol", "date"]).agg(expiries=("dte", "nunique"), rows=("dte", "size"))
    return {
        "symbol_days": int(len(per_day)),
        "expiries_per_symbol_day": {"min": int(per_day["expiries"].min()), "median": float(per_day["expiries"].median()),
                                    "max": int(per_day["expiries"].max())},
        "days_to_expiry": {"min": int(dte.min()), "max": int(dte.max())},
        "rows_per_symbol_day": {"median": float(per_day["rows"].median()), "max": int(per_day["rows"].max())},
    }


def compare(new: pd.DataFrame, old: pd.DataFrame, tolerance: float = TOLERANCE) -> dict:
    """
    log_iv21 of the new source minus the old one's, on the symbol-days both have.

    Args:
        new, old: [date, symbol, log_iv21]

    Returns:
        counts, mean and mean absolute difference, share of symbol-days within the
        tolerance, mean difference per symbol, and `passes`: |mean difference| <= tolerance
    """
    both = new.merge(old, on=["date", "symbol"], how="outer", suffixes=("_new", "_old"), indicator=True)
    common = both[both["_merge"] == "both"]
    if common.empty:
        raise ValueError("The two sources have no symbol-day in common.")
    diff = common["log_iv21_new"] - common["log_iv21_old"]
    return {
        "symbol_days": int(len(common)),
        "only_in_new": int((both["_merge"] == "left_only").sum()), "only_in_old": int((both["_merge"] == "right_only").sum()),
        "mean_difference": float(diff.mean()), "mean_absolute_difference": float(diff.abs().mean()),
        "sd_of_difference": float(diff.std(ddof=0)),
        "share_within_tolerance": float((diff.abs() <= tolerance).mean()),
        "by_symbol": {s: float(v) for s, v in diff.groupby(common["symbol"]).mean().items()},
        "tolerance": tolerance, "passes": bool(abs(diff.mean()) <= tolerance),
    }


def share_kept(chain: pd.DataFrame, bands=EXPIRY_BANDS) -> float:
    """The share of a source's (symbol, day, expiry) triples that the one-expiry-per-band rule keeps: 1.0 if the rule leaves the source as it is."""
    triples = lambda table: len(table[["act_symbol", "date", "expiration"]].drop_duplicates())
    kept = sum(triples(one_expiry_per_band(part, bands)) for _, part in chain.groupby("act_symbol"))
    return kept / triples(chain)


def _factor_table(chains: dict, filters: dict, bands=EXPIRY_BANDS) -> pd.DataFrame:
    """log_iv21 per symbol-day; `bands=None` uses every expiry the source lists."""
    tables = [implied_vol(chain if bands is None else one_expiry_per_band(chain, bands), filters).rename("log_iv21").rename_axis("date")
              .reset_index().assign(symbol=symbol) for symbol, chain in chains.items()]
    return pd.concat(tables, ignore_index=True)[["date", "symbol", "log_iv21"]]


def main():
    parser = argparse.ArgumentParser(description="V7: compare the 30-day implied vol of the two option sources on one development quarter")
    parser.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json; the last fold's test window is compared")
    parser.add_argument("--cache-dir", default=None, help="Where the second source's days are kept (default: <data dir>/../liquid_core_v7/dolt_days)")
    parser.add_argument("--output", default=str(ROOT / "runs" / "v7" / "bridge.json"))
    parser.add_argument("--workers", type=int, default=4, help="Requests in flight at once")
    parser.add_argument("--batch-days", type=int, default=4, help="Days of one symbol asked for in one request")
    args = parser.parse_args()

    config = load_config()
    symbols = [s for s in config["active_symbols_list"] if s not in NOT_IN_SECOND_SOURCE]
    _, start, end = load_test_windows(Path(args.folds_dir))[-1]
    assert end <= DEVELOPMENT_END, "the bridge check may only read development dates"
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(config["paths"]["data_dir"]).parent / "liquid_core_v7" / "dolt_days"

    commit = head_commit()
    print(f"Second source at commit {commit}. Fetching {len(symbols)} symbols, {start.date()} -> {end.date()} ...")
    step = lambda done, total, symbol, day, cached: (done % 100 == 0 or done == total) and print(f"   {done}/{total} symbol-days", flush=True)
    second = fetch_chain_days(symbols, start.date(), end.date(), cache_dir, progress=step, workers=args.workers, batch_days=args.batch_days)
    pattern = expiry_pattern(second)
    window = (EXPIRY_BANDS[0][0], EXPIRY_BANDS[-1][1])
    kept = share_kept(second)
    print(f"Second source: {pattern['symbol_days']} symbol-days, {pattern['expiries_per_symbol_day']['median']:.0f} expiries a day (median), "
          f"{pattern['days_to_expiry']['min']} to {pattern['days_to_expiry']['max']} days out, at most {pattern['rows_per_symbol_day']['max']} rows a day; "
          f"the one-expiry-per-band rule keeps {kept:.1%} of its expiries")

    first_ds = ds.dataset(Path(config["paths"]["raw_dir"]) / "option_chain.parquet")
    in_window = (pc.field("date") >= start.date()) & (pc.field("date") <= end.date())
    first = {s: first_ds.to_table(filter=in_window & (pc.field("act_symbol") == s)).to_pandas() for s in symbols}
    second = second.assign(date=pd.to_datetime(second["date"]), expiration=pd.to_datetime(second["expiration"]))
    second_by_symbol = {s: second[second["act_symbol"] == s] for s in symbols}

    filters = config["data"]["filters"]
    first_thinned = _factor_table(first, filters)
    result = compare(_factor_table(second_by_symbol, filters), first_thinned)
    unthinned = compare(first_thinned, _factor_table(first, filters, bands=None))
    whole = compare(_factor_table(second_by_symbol, filters), _factor_table(first, filters, bands=None))
    out = {"window": [str(start.date()), str(end.date())], "symbols": symbols, "second_source_commit": commit,
           "second_source_pattern": pattern, "expiry_bands": [list(band) for band in EXPIRY_BANDS], "expiry_window_days": list(window),
           "share_of_second_source_expiries_kept_by_the_rule": kept,
           "second_minus_first": result, "first_thinned_minus_first_whole": unthinned, "second_minus_first_whole": whole}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Second minus first source, {result['symbol_days']} symbol-days: mean {result['mean_difference']:+.4f}, "
          f"mean |difference| {result['mean_absolute_difference']:.4f}, {result['share_within_tolerance']:.0%} within {TOLERANCE} "
          f"-> {'PASSES' if result['passes'] else 'FAILS'}")
    print("By symbol: " + ", ".join(f"{s} {v:+.3f}" for s, v in result["by_symbol"].items()))
    print(f"Cutting the first source to one expiry per band changes its own value by {unthinned['mean_difference']:+.4f} "
          f"(mean |difference| {unthinned['mean_absolute_difference']:.4f}); against the uncut first source the second differs by "
          f"{whole['mean_difference']:+.4f} (mean |difference| {whole['mean_absolute_difference']:.4f})")
    ledger.record(ROOT / "runs" / "v7" / "ledger.json", {
        "name": "bridge check", "hypothesis": "second holdout",
        "what": f"log_iv21 from the second option source against the first, {start.date()} to {end.date()} (a development quarter), "
                f"both through linear_panel.implied_vol with the first source cut to one expiry per band (the second source's pattern).",
        "numbers": {**{k: result[k] for k in ("symbol_days", "mean_difference", "mean_absolute_difference", "share_within_tolerance")},
                    "share_of_second_source_expiries_kept_by_the_rule": kept,
                    "first_thinned_minus_first_whole_mean_absolute": unthinned["mean_absolute_difference"]},
        "verdict": "passes" if result["passes"] else "fails"})
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
