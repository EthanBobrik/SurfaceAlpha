"""
Fetch the raw option chain.

Routing:
  - 2008-01-02 → 2025-12-16:  philippdubach/options-data (no API key, pre-computed Greeks)
  - 2025-12-17 → present:     DoltHub (live/recent data)

Output:
  raw/option_chain.parquet/<SYMBOL>.parquet   one file per symbol, sorted by date.
  The folder reads as a single table with pandas.read_parquet or pyarrow.dataset,
  and each symbol is written in a stream, so memory stays bounded.

Caching:
  Downloaded source files live in paths.source_cache_dir (dubach_cache/, dolt_cache/).
  Point SOURCE_CACHE_DIR at an existing copy to build a new data directory without
  downloading anything again.

The volatility-history table is no longer fetched: build_canonical.py derives it
from the chain itself (see volregime.data.surface_factors).

Usage:
    python scripts/fetch_options.py
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.data.dolt_client import DoltClient
from volregime.data.dubach_client import DubachClient, OPTION_CHAIN_SCHEMA
from volregime.utils.config import load_config

# philippdubach/options-data covers up to this date (inclusive)
DUBACH_END = "2025-12-16"


def load_dolt_segment(cfg: dict, cache_dir: Path, start: str, end: str) -> pd.DataFrame:
    """DoltHub rows for [start, end], from the local cache when present."""
    cache_path = cache_dir / f"oc_{start}_{end}.parquet"
    if cache_path.exists():
        print(f"DoltHub cache hit: {start} → {end}")
        return pd.read_parquet(cache_path)

    print(f"Fetching DoltHub options via API: {start} → {end}")
    client = DoltClient(repo=cfg["data"]["dolthub"]["repo"], access_method="api")
    rows = client.query_option_chain(cfg["active_symbols_list"], start=start, end=end)
    if not rows.empty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(cache_path, index=False)
    client.save_provenance(Path(cfg["paths"]["raw_dir"]) / "fetch_options_meta.json")
    return rows


def to_chain_table(rows: pd.DataFrame) -> pa.Table:
    """Convert a DataFrame in the standard column layout to OPTION_CHAIN_SCHEMA."""
    rows = rows.copy()
    for col in ("date", "expiration"):
        rows[col] = pd.to_datetime(rows[col]).dt.date
    return pa.Table.from_pandas(rows[OPTION_CHAIN_SCHEMA.names], schema=OPTION_CHAIN_SCHEMA, preserve_index=False)


def main():
    load_dotenv()
    cfg = load_config()
    symbols = cfg["active_symbols_list"]
    start, end = cfg["data"]["date_range"]["start"], cfg["data"]["date_range"]["end"]

    raw_dir = Path(cfg["paths"]["raw_dir"])
    cache_root = Path(cfg["paths"]["source_cache_dir"])
    out_dir = raw_dir / "option_chain.parquet"
    if out_dir.is_file():
        print(f"{out_dir} is a single file from an older build — nothing to do. "
              "Delete it (or use a new DATA_DIR) to rebuild per symbol.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    dubach_end = min(pd.Timestamp(DUBACH_END), pd.Timestamp(end)).strftime("%Y-%m-%d")
    dubach = DubachClient(cache_dir=cache_root / "dubach_cache") if start <= dubach_end else None

    dolt_start = (pd.Timestamp(DUBACH_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    dolt_rows = load_dolt_segment(cfg, cache_root / "dolt_cache", dolt_start, end) if end >= dolt_start else pd.DataFrame()

    total = 0
    for symbol in symbols:
        out_path = out_dir / f"{symbol}.parquet"
        if out_path.exists():
            print(f"   {symbol}: already present, skipped")
            continue

        tmp_path = out_dir / f"{symbol}.parquet.tmp"
        n_rows = 0
        with pq.ParquetWriter(tmp_path, OPTION_CHAIN_SCHEMA) as writer:
            if dubach is not None:
                for table in dubach.iter_option_chain(symbol, start, dubach_end):
                    writer.write_table(table)
                    n_rows += table.num_rows
            recent = dolt_rows[dolt_rows["act_symbol"] == symbol] if len(dolt_rows) else dolt_rows
            if len(recent):
                recent = recent.sort_values(["date", "expiration", "strike", "call_put"])
                writer.write_table(to_chain_table(recent))
                n_rows += len(recent)

        if n_rows == 0:
            tmp_path.unlink()
            print(f"   {symbol}: no rows")
            continue
        tmp_path.rename(out_path)   # only a complete file gets the final name
        total += n_rows
        print(f"   {symbol}: {n_rows:>11,} rows")

    if dubach is not None:
        dubach.save_provenance(raw_dir / "fetch_dubach_meta.json")
    print(f"Option chain ready: {total:,} new rows -> {out_dir}")


if __name__ == "__main__":
    main()
