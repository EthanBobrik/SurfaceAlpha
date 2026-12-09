"""
Build the canonical tables: clean the raw option chain, attach the spot price,
compute moneyness / time to maturity, and apply the moneyness and maturity filters.

The option chain is processed one (symbol, year) at a time and written
incrementally, so memory stays bounded however many symbols or years are loaded.

Also written here, from the cleaned chain (selected by delta, so no spot price is involved):
    surface_factors.parquet        30-day ATM implied vol, term slope, skew, butterfly
    vol_history_canonical.parquet  IV / HV ranks, momentum and days-since-extreme features

Usage:
    python scripts/build_canonical.py
    python scripts/build_canonical.py --symbols AAPL XOM --output-dir /tmp/canonical_check
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.data.cleaning import (
    standardize_call_put, rename_iv_column, filter_quality, filter_moneyness, filter_maturity,
    detect_obs_frequency, drop_before_valid_from, atm_moneyness_by_year, check_atm_moneyness,
    pinned_iv_share_by_date,
)
from volregime.data.surface_factors import delta_surface_factors, vol_history_from_atm_iv
from volregime.data.vol_history import compute_vol_history_features
from volregime.data.underlying import compute_log_returns, build_spot_table
from volregime.utils.io import save_parquet, save_json
from volregime.utils.config import load_config


def clean_symbol_chain(chain: pd.DataFrame, spot: pd.DataFrame, config: dict):
    """
    Clean raw option rows for a single symbol (any date span).

    Args:
        chain: raw rows for a single act_symbol
        spot:  [date, spot] for that symbol (unadjusted price, see build_spot_table)

    Returns:
        (canonical rows,
         at-the-money check table, computed before the moneyness filter,
         per-date surface factors, selected by delta,
         dates dropped because the source's implied vols are unusable that day: [date, pinned_share])
    """
    data_cfg = config["data"]
    chain = standardize_call_put(chain)
    chain = rename_iv_column(chain)
    chain = drop_before_valid_from(chain, config["symbols"].get("symbol_valid_from"))
    chain = chain.assign(date=pd.to_datetime(chain["date"]).astype("datetime64[ns]"),
                         expiration=pd.to_datetime(chain["expiration"]).astype("datetime64[ns]"))

    spot = spot.assign(date=pd.to_datetime(spot["date"]).astype("datetime64[ns]"))
    chain = chain.merge(spot, on="date", how="inner")   # drops rows with no underlying price that day
    chain["moneyness"] = chain["strike"] / chain["spot"]
    chain["log_moneyness"] = np.log(chain["moneyness"])
    chain["tau"] = (chain["expiration"] - chain["date"]).dt.days / 365

    # whole dates on which the source's implied vols are unusable (must run on unfiltered rows)
    pinned = pinned_iv_share_by_date(chain, min_bid=data_cfg["filters"]["min_bid"])
    bad_dates = pinned[pinned > data_cfg["filters"].get("max_pinned_iv_share", 1.0)]
    chain = chain[~chain["date"].isin(bad_dates.index)]
    dropped = bad_dates.rename("pinned_share").rename_axis("date").reset_index()

    chain = filter_quality(chain, data_cfg["filters"])
    factors = delta_surface_factors(chain)
    atm = atm_moneyness_by_year(chain)

    chain = filter_moneyness(chain, data_cfg["moneyness"]["min"], data_cfg["moneyness"]["max"])
    chain = filter_maturity(chain, data_cfg["maturity"]["min_days"], data_cfg["maturity"]["max_days"])
    chain["obs_frequency"] = detect_obs_frequency(chain["date"]) if len(chain) else "daily"
    # (gap detection is deferred to build_surface.py, where surfaces are built date by date)
    return chain.reset_index(drop=True), atm, factors, dropped


def _to_arrow(clean: pd.DataFrame) -> pa.Table:
    """Arrow table with plain dates (date32), the type every reader of the canonical file expects."""
    table = pa.Table.from_pandas(clean, preserve_index=False)
    for col in ("date", "expiration"):
        i = table.schema.get_field_index(col)
        table = table.set_column(i, col, pc.cast(table[col], pa.date32()))
    return table


def _year_bounds(chain_ds, symbol: str) -> tuple[int, int]:
    dates = chain_ds.to_table(columns=["date"], filter=pc.field("act_symbol") == symbol)["date"]
    lo, hi = pc.min_max(dates).values()
    return lo.as_py().year, hi.as_py().year


def main():
    parser = argparse.ArgumentParser(description="Build canonical tables")
    parser.add_argument("--symbols", nargs="*", default=None,
                        help="Only these symbols (default: every symbol in the raw chain)")
    parser.add_argument("--output-dir", default=None,
                        help="Write here instead of paths.canonical_dir (useful for a dry run)")
    args = parser.parse_args()

    config = load_config()
    raw_dir = Path(config["paths"]["raw_dir"])
    cache_root = Path(config["paths"]["source_cache_dir"])
    canonical_dir = Path(args.output_dir) if args.output_dir else Path(config["paths"]["canonical_dir"])
    canonical_dir.mkdir(parents=True, exist_ok=True)

    underlying_all = pd.read_parquet(raw_dir / "underlying_all.parquet")
    market_state = pd.read_parquet(raw_dir / "market_state.parquet")

    # step 1: log returns on the underlying (adjusted close is right for returns)
    underlying_all = pd.concat(
        [compute_log_returns(g.sort_values("date")) for _, g in underlying_all.groupby("symbol")],
        ignore_index=True,
    )

    # step 2: the price the strikes were quoted against (unadjusted; see build_spot_table)
    spot_all = build_spot_table(underlying_all, cache_root / "dubach_cache" / "underlying")

    # step 3: clean, join and filter the option chain one (symbol, year) at a time.
    # option_chain.parquet is either one file or a folder of per-symbol files.
    chain_ds = ds.dataset(raw_dir / "option_chain.parquet")
    symbols = sorted(pc.unique(chain_ds.to_table(columns=["act_symbol"])["act_symbol"]).to_pylist())
    if args.symbols:
        symbols = [s for s in symbols if s in set(args.symbols)]

    out_path = canonical_dir / "options_canonical.parquet"
    writer, schema = None, None
    atm_tables, factor_tables, vol_history_tables, dropped_tables, kept_symbols = [], [], [], [], []
    n_raw = n_kept = 0
    date_min = date_max = None

    for symbol in symbols:
        spot = spot_all.loc[spot_all["symbol"] == symbol, ["date", "spot"]]   # assumes act_symbol == yf ticker
        first_year, last_year = _year_bounds(chain_ds, symbol)
        sym_raw = sym_kept = 0
        sym_factors = []
        for year in range(first_year, last_year + 1):
            in_year = ((pc.field("act_symbol") == symbol)
                       & (pc.field("date") >= datetime.date(year, 1, 1))
                       & (pc.field("date") <= datetime.date(year, 12, 31)))
            raw = chain_ds.to_table(filter=in_year).to_pandas()
            if raw.empty:
                continue
            clean, atm, factors, dropped = clean_symbol_chain(raw, spot, config)
            sym_raw += len(raw)
            atm_tables.append(atm)
            if len(dropped):
                dropped_tables.append(dropped.assign(symbol=symbol))
            if len(factors):
                sym_factors.append(factors)
            if clean.empty:
                continue

            table = _to_arrow(clean)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(out_path, schema)
            writer.write_table(table.cast(schema))

            sym_kept += len(clean)
            date_min = clean["date"].min() if date_min is None else min(date_min, clean["date"].min())
            date_max = clean["date"].max() if date_max is None else max(date_max, clean["date"].max())

        n_raw += sym_raw
        n_kept += sym_kept
        print(f"   {symbol}: {sym_raw:>11,} raw -> {sym_kept:>11,} canonical rows ({first_year}-{last_year})")
        if sym_kept:
            kept_symbols.append(symbol)

        # step 4 (per symbol): spot-free ATM implied vol -> surface factors + volatility history
        factors = pd.concat(sym_factors, ignore_index=True) if sym_factors else pd.DataFrame()
        if len(factors):
            factors.insert(1, "symbol", symbol)
            factor_tables.append(factors)
            prices = underlying_all[underlying_all["symbol"] == symbol]
            vol_history_tables.append(vol_history_from_atm_iv(
                factors.set_index("date")["atm_iv"],
                pd.Series(prices["adj_close"].to_numpy(dtype="float64"), index=pd.to_datetime(prices["date"])),
                symbol,
            ))

    if writer is not None:
        writer.close()

    # step 5: the spot price must agree with the strikes, or every surface is misaligned
    atm_all = pd.concat(atm_tables, ignore_index=True) if atm_tables else pd.DataFrame()
    atm_all.to_csv(canonical_dir / "atm_moneyness_check.csv", index=False)
    check_atm_moneyness(atm_all)
    print(f"ATM check passed: 50-delta moneyness between {atm_all['atm_moneyness'].min():.3f} "
          f"and {atm_all['atm_moneyness'].max():.3f} across {len(atm_all)} symbol-years")

    # dates dropped by the implied-vol quality screen, for the record
    dropped_all = (pd.concat(dropped_tables, ignore_index=True) if dropped_tables
                   else pd.DataFrame(columns=["date", "pinned_share", "symbol"]))
    dropped_all[["symbol", "date", "pinned_share"]].to_csv(canonical_dir / "dropped_dates.csv", index=False)
    if len(dropped_all):
        by_year = dropped_all.groupby([dropped_all["symbol"], pd.to_datetime(dropped_all["date"]).dt.year]).size()
        print(f"Dropped {len(dropped_all):,} symbol-dates with unusable source implied vols "
              f"({by_year.index.get_level_values(1).min()}-{by_year.index.get_level_values(1).max()}); "
              "see dropped_dates.csv")

    # step 6: remaining canonical tables
    surface_factors = pd.concat(factor_tables, ignore_index=True)
    vol_history_raw = pd.concat(vol_history_tables, ignore_index=True)
    vol_history_features = compute_vol_history_features(vol_history_raw, config["data"]["vol_history"]["features"])
    save_parquet(underlying_all, canonical_dir / "underlying_canonical.parquet")
    save_parquet(market_state, canonical_dir / "market_state_canonical.parquet")
    save_parquet(vol_history_features, canonical_dir / "vol_history_canonical.parquet")
    save_parquet(surface_factors, canonical_dir / "surface_factors.parquet")

    save_json({
        "rows": {"options_raw": n_raw, "options": n_kept, "underlying": len(underlying_all),
                 "market_state": len(market_state), "vol_history": len(vol_history_features),
                 "surface_factors": len(surface_factors)},
        "symbols": kept_symbols,
        "symbol_dates_dropped_bad_iv": int(len(dropped_all)),
        "date_range": [str(pd.Timestamp(date_min).date()), str(pd.Timestamp(date_max).date())],
        "spot_source": "unadjusted close (options source, yfinance un-split as fallback)",
        "vol_history_source": "30-day ATM implied vol selected by delta (spot-free); 21-day realised vol",
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }, canonical_dir / "build_canonical_meta.json")

    print(f"Canonical build complete: {n_raw:,} raw -> {n_kept:,} rows, {len(kept_symbols)} symbols.")


if __name__ == "__main__":
    main()
