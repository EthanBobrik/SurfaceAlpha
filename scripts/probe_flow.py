"""
V7, hypotheses H3 and H4: a short-dated implied vol, and option volume and open interest.

H3  At 5 days the earnings flags may only repair a mismatch: the 30-day implied vol
    spreads an earnings day over a month. With a 7-day implied vol in the model, do
    the flags still add anything? If not, short-dated options already knew.
H4  Everything else in the project is a price. Do four features built from what was
    traded and what is held (data/option_flow.py) improve the forecast? One test of
    the four together, at 5 or 21 days, whichever shows the larger gain on the
    windows before development.

Both read the raw option files (contracts 1 to 60 days from expiry), because the
cleaned chain keeps neither volume nor open interest. Rows after the development
window are never read. Rules and definitions: runs/v7/preregistration.json.

Usage:
    python scripts/probe_flow.py --folds-dir runs/liquid_core_v6/outputs
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_horizons import (EARNINGS_FILE, FAMILY, HAR, IV, NOTE, at_horizon, complete_rows, load_base, run_hypothesis,
                            summarise, to_ledger, windows_before)
from probe_improvements import _fold_mean_qlike, walk_forward
from probe_surface_factors import DEVELOPMENT_END, load_test_windows
from volregime.data.earnings import EARNINGS_COLUMNS
from volregime.data.option_flow import FLOW_COLUMNS, symbol_features
from volregime.utils import ledger
from volregime.utils.config import load_config

RAW_COLUMNS = ["date", "expiration", "type", "bid", "ask", "volume", "open_interest", "implied_volatility", "delta", "gamma"]
SHORT_IV = ["log_iv7"]
H3 = {
    "question": "Do the earnings flags still help once a 7-day implied vol is in the model?",
    "models": {"har": HAR, "har_iv": HAR + IV, "har_iv_earn": HAR + IV + EARNINGS_COLUMNS,
               "har_iv_iv7": HAR + IV + SHORT_IV, "har_iv_iv7_earn": HAR + IV + SHORT_IV + EARNINGS_COLUMNS},
    "candidate": "har_iv_iv7_earn", "reference": "har_iv_iv7", "group": None,
    "also": [("har_iv_iv7", "har_iv"),            # what the 7-day implied vol adds by itself
             ("har_iv_earn", "har_iv")],          # H1's comparison on these rows, single level constant
}
H4 = {
    "question": "Does a block of four option-flow features improve the forecast?",
    "models": {"har": HAR, "har_iv": HAR + IV, "har_iv_flow": HAR + IV + FLOW_COLUMNS},
    "candidate": "har_iv_flow", "reference": "har_iv", "group": None, "also": [],
}
H4_HORIZONS = (5, 21)


def read_pieces(path: Path, start, end):
    """
    The raw rows of one symbol's file, one row group at a time, dated from `start` (or the beginning) to `end`.

    Yields:
        DataFrames with RAW_COLUMNS. No row after `end` is ever returned.
    """
    file = pq.ParquetFile(path)
    for i in range(file.metadata.num_row_groups):
        rows = file.read_row_group(i, columns=RAW_COLUMNS).to_pandas()
        rows["date"] = pd.to_datetime(rows["date"])
        keep = rows["date"] <= pd.Timestamp(end)
        if start is not None:
            keep &= rows["date"] >= pd.Timestamp(start)
        if keep.any():
            yield rows[keep]


def build_features(options_dir: Path, symbols: list[str], filters: dict, valid_from: dict | None, end) -> pd.DataFrame:
    """
    Flow features and the 7-day implied vol for every symbol.

    Args:
        options_dir: folder with one raw file per symbol, <symbol in lower case>.parquet
        valid_from: symbol -> first date its ticker is the right security (configs/symbols.yaml)
        end: last date read

    Returns:
        [date, symbol, log_iv7] + FLOW_COLUMNS. log_iv7 is the log of the 7-day
        at-the-money implied vol in 5-trading-day units.
    """
    tables = []
    for symbol in symbols:
        path = Path(options_dir) / f"{symbol.lower()}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"No raw option file for {symbol}: {path}")
        features = symbol_features(read_pieces(path, (valid_from or {}).get(symbol), end), filters)
        features.insert(1, "symbol", symbol)
        features.insert(2, "log_iv7", np.log(features.pop("iv7").astype("float64") * np.sqrt(5.0 / 252.0)))
        tables.append(features)
    out = pd.concat(tables, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out[["date", "symbol", "log_iv7"] + FLOW_COLUMNS]


def earlier_gain(preds: pd.DataFrame, candidate: str, reference: str) -> float:
    """Fold-mean QLIKE of `<reference>+static` minus that of `<candidate>+static` on the windows before development."""
    before = preds[preds["fold"] < 0]
    target, fold = before["target_rv"].to_numpy(), before["fold"].to_numpy()
    score = lambda model: _fold_mean_qlike(before[f"{model}+static"].to_numpy(), target, fold)
    return float(score(reference) - score(candidate))


def pick_horizon(gains: dict[int, float]) -> int:
    """The horizon with the larger gain on the earlier windows."""
    return max(gains, key=gains.get)


def main():
    parser = argparse.ArgumentParser(description="V7 H3 and H4: 7-day implied vol and option-flow features")
    parser.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json (the development test windows)")
    parser.add_argument("--earnings-file", default=str(EARNINGS_FILE))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "v7" / "probe_flow"))
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the feature table from the raw option files")
    parser.add_argument("--check", action="store_true", help="A reproduction run: nothing is written to the ledger")
    args = parser.parse_args()

    config = load_config()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading the samples ...")
    base, returns, gap = load_base(config)
    symbols = sorted(base["symbol"].unique())

    feature_file = out_dir / "option_flow.parquet"
    if feature_file.exists() and not args.rebuild:
        features = pd.read_parquet(feature_file)
    else:
        print(f"Building the features from the raw option files of {len(symbols)} symbols ...")
        features = build_features(Path(config["paths"]["source_cache_dir"]) / "dubach_cache" / "options", symbols,
                                  config["data"]["filters"], config["symbols"].get("symbol_valid_from"), DEVELOPMENT_END)
        features.to_parquet(feature_file, index=False)
    assert features["date"].max() <= DEVELOPMENT_END, "the feature table reaches past the development window"

    development = load_test_windows(Path(args.folds_dir))
    panels = {h: at_horizon(config, base, returns, h, args.earnings_file).merge(features, on=["date", "symbol"], how="left")
              for h in H4_HORIZONS}
    in_dev = panels[5]["date"] >= development[0][1]
    coverage = {c: float(panels[5].loc[in_dev, c].notna().mean()) for c in SHORT_IV + FLOW_COLUMNS}
    print("Share of development rows with each feature: " + ", ".join(f"{c} {v:.3f}" for c, v in coverage.items()))

    report = {"target_check_max_abs_diff": gap, "family_size": FAMILY, "note": NOTE,
              "share_of_development_rows_with_feature": coverage, "hypotheses": {}}

    # H3 at 5 days
    preds, result = run_hypothesis("H3", H3, panels[5], windows_before(panels[5], development, 5), development, 5)
    report["hypotheses"]["H3"] = result
    preds.to_parquet(out_dir / "predictions_H3.parquet", index=False)
    summarise("H3", result)
    if not args.check:
        to_ledger("H3", result)

    # H4: the horizon is chosen on the windows before development, then tested once
    gains = {}
    for h in H4_HORIZONS:
        rows = complete_rows(panels[h], H4["models"]).reset_index(drop=True)
        before = walk_forward(rows, windows_before(panels[h], development, h), h, feature_sets=H4["models"], static_bases=list(H4["models"]))
        gains[h] = earlier_gain(before, H4["candidate"], H4["reference"])
    h4 = pick_horizon(gains)
    print("\nH4 horizon, chosen on the earlier windows: " + ", ".join(f"{h} days gain {g:+.4f}" for h, g in gains.items()) + f" -> {h4} days")
    if not args.check:
        ledger.record(ROOT / "runs" / "v7" / "ledger.json", {
            "name": "H4 horizon choice on the earlier windows", "hypothesis": "H4",
            "what": "Fold-mean QLIKE gain of har + log_iv21 + the four flow features over har + log_iv21 (each with its "
                    "level constant) on the windows before development, at 5 and at 21 days. The larger decides the horizon of the one test.",
            "numbers": {f"gain_{h}_days": g for h, g in gains.items()}, "verdict": f"{h4} days chosen"})

    preds, result = run_hypothesis("H4", H4, panels[h4], windows_before(panels[h4], development, h4), development, h4)
    result["horizon_choice"] = {"gain_on_earlier_windows": {str(h): g for h, g in gains.items()}, "chosen": h4}
    report["hypotheses"]["H4"] = result
    preds.to_parquet(out_dir / "predictions_H4.parquet", index=False)
    summarise("H4", result)
    if not args.check:
        to_ledger("H4", result)

    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_dir}/report.json")


if __name__ == "__main__":
    main()
