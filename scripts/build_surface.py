"""
Build the model-ready samples from the canonical tables.

For every symbol, all samples are stacked into ONE file:

    processed/arrays/<SYMBOL>.npz      surface, returns, vol_history, market_state, anchors, targets
    processed/sample_index.parquet     date, symbol, row (position inside the symbol's arrays), ...
    processed/build_surface_meta.json

(Up to V5 every sample was five small .pt files. On a drive with 1 MB clusters that
was 129k files and ~250 GB for ~200 MB of data.)

Usage:
    python scripts/build_surface.py
    python scripts/build_surface.py --symbols SPY XOM --output-dir /tmp/processed_check
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.data.samples import ARRAY_NAMES, VOL_HISTORY_COLUMNS, build_symbol_samples
from volregime.data.surface_builder import CHANNELS
from volregime.data.surface_factors import ANCHOR_COLUMNS
from volregime.utils.config import load_config
from volregime.utils.io import save_json

OPTION_COLUMNS = ["date", "call_put", "iv", "bid", "ask", "delta", "vega", "spot", "moneyness", "tau",
                  "obs_frequency"]


def main():
    parser = argparse.ArgumentParser(description="Build model-ready samples")
    parser.add_argument("--symbols", nargs="*", default=None, help="Only these symbols")
    parser.add_argument("--output-dir", default=None,
                        help="Write here instead of paths.processed_dir (useful for a dry run)")
    args = parser.parse_args()

    config = load_config()
    canonical_dir = Path(config["paths"]["canonical_dir"])
    processed_dir = Path(args.output_dir) if args.output_dir else Path(config["paths"]["processed_dir"])
    arrays_dir = processed_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    options_ds = ds.dataset(canonical_dir / "options_canonical.parquet")
    underlying = pd.read_parquet(canonical_dir / "underlying_canonical.parquet")
    market_state = pd.read_parquet(canonical_dir / "market_state_canonical.parquet")
    vol_history = pd.read_parquet(canonical_dir / "vol_history_canonical.parquet")
    surface_factors = pd.read_parquet(canonical_dir / "surface_factors.parquet")

    symbols = sorted(pc.unique(options_ds.to_table(columns=["act_symbol"])["act_symbol"]).to_pylist())
    if args.symbols:
        symbols = [s for s in symbols if s in set(args.symbols)]

    index_frames, skipped_total, per_symbol = [], {}, {}
    for symbol in symbols:
        options = options_ds.to_table(columns=OPTION_COLUMNS, filter=pc.field("act_symbol") == symbol).to_pandas()
        arrays, index, skipped = build_symbol_samples(
            symbol, options,
            underlying[underlying["symbol"] == symbol],
            market_state,
            vol_history[vol_history["act_symbol"] == symbol],
            surface_factors[surface_factors["symbol"] == symbol],
            config,
        )
        for name, count in skipped.items():
            skipped_total[name] = skipped_total.get(name, 0) + count
        if len(index) == 0:
            print(f"   {symbol}: no samples")
            continue

        np.savez(arrays_dir / f"{symbol}.npz", **{name: arrays[name] for name in ARRAY_NAMES})
        index_frames.append(index)
        per_symbol[symbol] = {"samples": int(len(index)), "first": index["date"].iloc[0], "last": index["date"].iloc[-1]}
        print(f"   {symbol}: {len(index):>5} samples  {index['date'].iloc[0]} -> {index['date'].iloc[-1]}")

    sample_index = pd.concat(index_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    sample_index.to_parquet(processed_dir / "sample_index.parquet", index=False)

    save_json({
        "num_samples": int(len(sample_index)),
        "symbols": per_symbol,
        "skipped": skipped_total,
        "layout": "arrays/<SYMBOL>.npz, rows addressed by sample_index.row",
        "arrays": ARRAY_NAMES,
        "surface_channels": list(CHANNELS),
        "vol_history_columns": VOL_HISTORY_COLUMNS,
        "anchor_columns": ANCHOR_COLUMNS,
        "target_columns": ["log_forward_rv", "tail_indicator", "regime_label"],
        "returns_window": "L trading days ending on the sample date (inclusive)",
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }, processed_dir / "build_surface_meta.json")

    print(f"Built {len(sample_index):,} samples for {len(per_symbol)} symbols "
          f"({sample_index['date'].min()} -> {sample_index['date'].max()})")
    print(f"Skipped: {skipped_total}")


if __name__ == "__main__":
    main()
