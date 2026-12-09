"""
V7: the second holdout. Freeze first, then run once.

    python scripts/holdout_v7.py freeze --folds-dir runs/liquid_core_v6/outputs
    python scripts/holdout_v7.py run

`freeze` scores development forecasts only. It rebuilds the inputs of the two claims
(evaluation/second_holdout.py) the way the 2026 data will have to be built: the 12
symbols the second option source carries, every chain cut to the expiries that source
lists (one per band, data/linear_panel.one_expiry_per_band), implied vol through
data/linear_panel.py. It scores the claims on the 28 development folds, works out how
often the three-fold rule passes there, and writes runs/liquid_core_v7_holdout/freeze.json:
the claims, the folds' dates, the coverage rule, and the hashes of the code, the configs
and every input file. Of the data dated after the development window it reads dates and
row counts only (which days traded, which symbol-days the second source's files hold);
no later price, implied vol or forecast enters any number in the freeze.

`run` stops before any download if a frozen file, an input file, the bridge report or a
package version differs from the freeze, or if a result exists (as a file or in the
ledger). It then downloads what is missing (prices from Yahoo Finance, option chains
from DoltHub: ticker symbols and dates only), and stops before any forecast is scored if

    a symbol has no price on a trading day of the download, or a price on a closed day
    the two price downloads disagree on a shared day
    a fold day has rows for some but fewer than half of the symbols, or more than 5% of the
    folds' symbol-days have no row (the second source leaves about 2% out). A fold day with
    no row for any symbol is a day the source does not have: it is left out and named
    the development part of the panel it built is not the frozen development panel

The folds are the calendar's: three back-to-back windows of 63 trading days after
2026-01-22, fixed in the freeze, whatever days the downloads hold. Every attempt is
written to run_log.json and the ledger before its first download; an attempt that
stopped before scoring can be repeated, a scored one cannot. There is no flag to run
it twice, and after a started run the freeze can only be rewritten with a stated reason.

Models are refit per fold on every row dated at least 22 trading days before the
test window. That includes the first holdout's days as training rows, as in any
walk-forward; they are never scored here.
"""

import argparse
import datetime
import json
import math
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bridge_check import share_kept
from probe_horizons import complete_rows
from probe_improvements import walk_forward
from probe_surface_factors import DEVELOPMENT_END, load_test_windows
from volregime.data.dolt_days import ROW_LIMIT, fetch_chain_days, head_commit
from volregime.data.linear_panel import EXPIRY_BANDS, build_panel, thin
from volregime.data.symbol_map import SymbolMap
from volregime.data.underlying import fetch_underlying
from volregime.evaluation.second_holdout import (CLAIMS, HORIZON, MODELS, STATIC, changed_files, hash_file, hash_files, hash_table,
                                                 later_windows, pass_rates, score_claim)
from volregime.evaluation.verdict import gain_and_error
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.utils import ledger
from volregime.utils.config import load_config

OUT_DIR = ROOT / "runs" / "liquid_core_v7_holdout"  # the one place the freeze, the run log and the result live: the lock is per folder
LEDGER = ROOT / "runs" / "v7" / "ledger.json"
BRIDGE = ROOT / "runs" / "v7" / "bridge.json"
NOT_IN_SECOND_SOURCE = ("QQQ", "IWM")
FIRST_HOLDOUT_END = pd.Timestamp("2026-01-22")     # last test day of fold 30; the second holdout starts on the next trading day
FIRST_SOURCE_END = pd.Timestamp("2025-12-16")      # last day of the first option source in raw/option_chain.parquet; DoltHub rows follow
PRICE_TOLERANCE = 0.002                            # largest gap allowed between the two price downloads on a shared day (log return)
TEST_SIZE, FIRST_FOLD, FOLDS = 63, 31, 3
# Full-day closures of the New York Stock Exchange from 2025-12-17 to the end of 2026. The folds are counted on
# this calendar, not on the days a download happens to hold; `freeze` checks it against the trading days on disk
# and `run` against every day of the new price download.
MARKET_HOLIDAYS = ("2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
                   "2026-09-07", "2026-11-26", "2026-12-25")
CALENDAR = (FIRST_SOURCE_END + pd.Timedelta(days=1), pd.Timestamp("2026-12-31"))
# The second source leaves out about 2% of symbol-days (measured in `freeze` on the days already on disk), never a whole day.
# A fold day with no row for any symbol is a day the source does not have; it is left out (amended after attempt 1, see DEVIATIONS).
COVERAGE_RULE = {"most_symbol_days_missing": 0.05, "smallest_share_of_symbols_on_a_fold_day": 0.5, "fold_days_without_any_row": "left out"}
CHAIN_COLUMNS = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta"]
FROZEN_FILES = ["configs/backtest.yaml", "configs/data.yaml", "configs/default.yaml", "configs/model.yaml", "configs/symbols.yaml",
                "configs/training.yaml", "runs/v7/preregistration.json"]
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy", "sklearn": "scikit-learn",
            "statsmodels": "statsmodels", "yfinance": "yfinance", "requests": "requests"}    # what fits, tests, or fetches a scored number
DEVIATIONS = [
    "2026-12-06. The pre-registration says the second holdout is 'not downloaded until the candidates are frozen'. Option chains to "
    "2026-03-20 and prices to 2026-03-19 were already on disk, from the V6 download of March 2026. Before the freeze, three things were "
    "read from that segment: the days to expiry of the listed expiries (to set the expiry bands), the number of rows per day (against "
    "the API's row limit) and which symbol-days are missing (to set the coverage rule). No price, implied vol or forecast dated after "
    "2026-01-22 entered any number or choice.",
    "2026-12-06. 'Thinned to that source's expiries' is implemented as one expiry per band: per day the expiry nearest 14, 28, 42 and 56 "
    "calendar days out, within 14-20, 21-34, 35-45 and 46-66 days. The second source's nearest expiry is sometimes 10 to 13 days out; "
    "it is dropped in both periods, in line with the clause that nothing is claimed for expiries under 14 days.",
    "2026-12-06. A coverage rule was added, which the pre-registration does not have: the folds are not scored if more than 5% of their "
    "symbol-days have no row or a fold day has rows for fewer than half the symbols. The folds' dates are fixed by the market calendar.",
    "2026-12-06. G3 is not tested: H1 was INCONCLUSIVE. Two claims remain; the registered family size of 3 enters no number, since the "
    "three-fold rule carries no correction for the number of claims.",
    "2026-12-07. The registration allows one run. Here an attempt that stops before any forecast is scored (an incomplete or "
    "inconsistent download) may be started again; every attempt is written to run_log.json and the ledger before its first "
    "download, and only one can be scored.",
    "2026-12-07. The coverage rule was amended after attempt 1 stopped before scoring. The second source has no rows, for any "
    "ticker, on four trading days in the folds (2026-05-01, 2026-05-13, 2026-05-14 and 2026-09-29; checked on AMD, IBM and KO as "
    "well). The frozen rule refused a fold day with fewer than half the symbols, so it refused these. Such a day is now left out: the "
    "folds keep their calendar dates, the day is named in the result, and its symbol-days count against the 5% allowance. A day with "
    "some symbols but fewer than half is still refused. The change was decided on which days are missing; no price, implied vol "
    "or forecast of the folds had been looked at.",
    "2026-12-06. The bridge check was run three times as the expiry rule was fixed (an expiry window of 10 to 66 days, bands from 10 "
    "days, bands from 14 days). It passed each time; all three are in the ledger and the last is the one frozen.",
]


def trading_days(start, end) -> pd.DatetimeIndex:
    """The days the market is open from `start` to `end`, both included: weekdays that are not in MARKET_HOLIDAYS."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < CALENDAR[0] or end > CALENDAR[1]:
        raise ValueError(f"The holiday list covers {CALENDAR[0].date()} to {CALENDAR[1].date()}; {start.date()} to {end.date()} was asked for.")
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.to_datetime(list(MARKET_HOLIDAYS)))]


def holdout_folds(after=FIRST_HOLDOUT_END, test_size: int = TEST_SIZE, first_fold: int = FIRST_FOLD, count: int = FOLDS) -> list[tuple]:
    """The folds, by the calendar: [(fold, its trading days)], back to back, the first starting on the first trading day after `after`."""
    days = trading_days(pd.Timestamp(after) + pd.Timedelta(days=1), CALENDAR[1])
    if len(days) < test_size * count:
        raise ValueError(f"{count} folds need {test_size * count} trading days after {pd.Timestamp(after).date()}; the calendar has {len(days)}.")
    return [(first_fold + k, days[k * test_size:(k + 1) * test_size]) for k in range(count)]


def last_target_day(folds: list[tuple], horizon: int = HORIZON) -> pd.Timestamp:
    """The last day whose price is needed: the target of the last fold day ends `horizon` trading days after it."""
    last = folds[-1][1][-1]
    return trading_days(last + pd.Timedelta(days=1), CALENDAR[1])[horizon - 1]


def holes(table: pd.DataFrame, by: str, days, symbols: list[str]) -> list[tuple[str, str]]:
    """Every (symbol, day) of `symbols` x `days` without a row, as (symbol, 'YYYY-MM-DD'), by symbol then day."""
    have = set(zip(table[by].astype(str), pd.to_datetime(table["date"]).dt.normalize()))
    return [(symbol, str(day.date())) for symbol in symbols for day in pd.DatetimeIndex(days) if (symbol, day) not in have]


def check_days(table: pd.DataFrame, by: str, days, symbols: list[str], what: str) -> None:
    """Stop unless every symbol has a row on every one of `days`, and none on another day between the first and the last of them."""
    days = pd.DatetimeIndex(days)
    missing = holes(table, by, days, symbols)
    dates = pd.to_datetime(table["date"]).dt.normalize()
    off = table[by].isin(symbols) & (dates >= days[0]) & (dates <= days[-1]) & ~dates.isin(days)
    closed = sorted(set(zip(table.loc[off, by].astype(str), dates[off].dt.strftime("%Y-%m-%d"))))
    if missing or closed:
        say = lambda pairs: ", ".join(f"{symbol} {day}" for symbol, day in pairs[:8]) + (f" and {len(pairs) - 8} more" if len(pairs) > 8 else "")
        raise ValueError(f"The {what} are not complete from {days[0].date()} to {days[-1].date()}."
                         + (f" Missing: {say(missing)}." if missing else "")
                         + (f" On days the calendar calls closed: {say(closed)}." if closed else ""))


def read_chain(path: Path, window: tuple[int, int], end=None) -> pd.DataFrame:
    """
    One symbol's raw chain, read a row group at a time and cut to the expiry window as it is read.

    Args:
        window: (fewest, most) days to expiry kept
        end: no row dated after this is returned
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No raw option chain at {path}")
    file, pieces = pq.ParquetFile(path), []
    for i in range(file.metadata.num_row_groups):
        rows = file.read_row_group(i, columns=CHAIN_COLUMNS).to_pandas()
        rows["date"], rows["expiration"] = pd.to_datetime(rows["date"]), pd.to_datetime(rows["expiration"])
        if end is not None:
            rows = rows[rows["date"] <= pd.Timestamp(end)]
        pieces.append(thin(rows, *window))
    return pd.concat(pieces, ignore_index=True)


def rows_per_day(path: Path, after=None) -> pd.Series:
    """Rows of each day in one symbol's raw chain file (only the date column is read), optionally only the days after `after`."""
    file, counts = pq.ParquetFile(path), []
    for i in range(file.metadata.num_row_groups):
        dates = pd.to_datetime(file.read_row_group(i, columns=["date"]).column("date").to_pandas())
        counts.append(dates[dates > pd.Timestamp(after)].value_counts() if after is not None else dates.value_counts())
    return pd.concat(counts).groupby(level=0).sum().sort_index()


def join_chains(old: pd.DataFrame, recent: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """One symbol's chain: the rows of its raw file, then the newly downloaded rows of the days after the file's last day."""
    last = pd.to_datetime(old["date"]).max()
    new = recent[(recent["act_symbol"] == symbol) & (pd.to_datetime(recent["date"]) > last)]
    new = new.assign(date=pd.to_datetime(new["date"]), expiration=pd.to_datetime(new["expiration"]))
    return pd.concat([old[CHAIN_COLUMNS], new[CHAIN_COLUMNS]], ignore_index=True)


def splice_returns(old: pd.DataFrame, new_prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Daily log returns: the old table as it is, plus the days after it from a newer price download.

    A newer download restates adjusted prices for later dividends, which leaves log
    returns unchanged, so old days keep their old values and the overlap is only compared.

    Args:
        old: [date, symbol, log_return]
        new_prices: [date, symbol, adj_close]; must start on or before each symbol's last old day

    Returns:
        (returns [date, symbol, log_return], {overlap_days, largest_difference} on the shared days)
    """
    old = old.assign(date=pd.to_datetime(old["date"]))[["date", "symbol", "log_return"]]
    new_prices = new_prices.assign(date=pd.to_datetime(new_prices["date"])).sort_values(["symbol", "date"])
    bad = new_prices[~(np.isfinite(new_prices["adj_close"].astype(float)) & (new_prices["adj_close"] > 0))]
    if len(bad):                                    # dropping it would join the two returns around it into one
        raise ValueError("The new prices have no usable adjusted close for "
                         + ", ".join(f"{symbol} {day.date()}" for symbol, day in zip(bad["symbol"], bad["date"])) + ".")
    parts, overlap_days, largest = [old], 0, 0.0
    for symbol, prices in new_prices.groupby("symbol"):
        fresh = pd.DataFrame({"date": prices["date"], "symbol": symbol,
                              "log_return": np.log(prices["adj_close"] / prices["adj_close"].shift(1))}).dropna()
        own = old[old["symbol"] == symbol]
        last = own["date"].max()
        if not (prices["date"] <= last).any():
            raise ValueError(f"{symbol}: the new prices start after the old returns end ({last.date()}); the first new return cannot be computed.")
        shared = fresh.merge(own, on=["date", "symbol"], suffixes=("_new", "_old")).dropna()
        overlap_days += len(shared)
        if len(shared):
            largest = max(largest, float((shared["log_return_new"] - shared["log_return_old"]).abs().max()))
        parts.append(fresh[fresh["date"] > last])
    out = pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    return out, {"overlap_days": int(overlap_days), "largest_difference": largest}


def excluded_days(path: Path, symbols: list[str]) -> dict[str, list[pd.Timestamp]]:
    """Per symbol, the days the canonical build dropped because the first source's implied vols were unusable."""
    table = pd.read_csv(path, parse_dates=["date"])
    return {s: sorted(table.loc[table["symbol"] == s, "date"]) for s in symbols if (table["symbol"] == s).any()}


def check_freeze(freeze: dict, root: Path) -> None:
    """Stop unless every frozen file still has its frozen content."""
    changed = changed_files(freeze["hashes"]["code"], root)
    if changed:
        raise RuntimeError("These files changed after the freeze, so the run would not test what was frozen: " + ", ".join(changed))


def coverage(rows: pd.DataFrame, folds: list[tuple], symbols: list[str]) -> dict:
    """How much of symbols x fold days has a row in `rows` [date, symbol]: the count, the symbol-days without one, the thinnest day."""
    days = pd.DatetimeIndex(np.concatenate([np.asarray(days, dtype="datetime64[ns]") for _, days in folds]))
    inside = rows[rows["symbol"].isin(symbols) & pd.to_datetime(rows["date"]).isin(days)]
    missing = holes(inside, "symbol", days, symbols)
    per_day = inside.groupby(pd.to_datetime(inside["date"]))["symbol"].nunique().reindex(days, fill_value=0)
    some = per_day[per_day > 0]                    # a day with no row at all is a day the source lacks: left out, not a thin day
    total = len(days) * len(symbols)
    return {"symbol_days": total, "scored": total - len(missing), "share_missing": len(missing) / total, "missing": [list(pair) for pair in missing],
            "days_without_any_row": [str(day.date()) for day in per_day.index[per_day == 0]],
            "fewest_symbols_on_a_day": int(some.min()) if len(some) else 0,
            "day_with_fewest_symbols": str(some.idxmin().date()) if len(some) else None}


def run_once(panel: pd.DataFrame, folds: list[tuple], out_dir: Path, symbols: list[str], rule: dict | None = None,
             extra: dict | None = None) -> dict:
    """
    Score the claims on the folds given and write result.json. Refuses if a result exists, and scores nothing if the folds are not covered.

    Args:
        panel: [date, symbol] + HAR terms + log_iv21 + target_rv, every row available (training and test)
        folds: [(fold, its trading days)] by the calendar; a day the panel lacks does not move them
        symbols: the symbols scored; a fold symbol-day without a complete row counts as missing
        rule: most_symbol_days_missing (share) and smallest_share_of_symbols_on_a_fold_day; COVERAGE_RULE if not given
        extra: anything to store with the result (sources, checks)
    """
    out_dir, rule = Path(out_dir), COVERAGE_RULE if rule is None else rule
    if (out_dir / "result.json").exists():
        raise FileExistsError(f"The second holdout has already been run: {out_dir / 'result.json'} exists. It is run once.")
    rows = complete_rows(panel[panel["symbol"].isin(symbols)], MODELS).reset_index(drop=True)
    cover = coverage(rows, folds, symbols)
    need, problems = math.ceil(rule["smallest_share_of_symbols_on_a_fold_day"] * len(symbols)), []
    if cover["fewest_symbols_on_a_day"] < need:
        problems.append(f"{cover['day_with_fewest_symbols']} has rows for {cover['fewest_symbols_on_a_day']} of {len(symbols)} symbols "
                        f"(at least {need} are needed)")
    if cover["share_missing"] > rule["most_symbol_days_missing"]:
        problems.append(f"{cover['share_missing']:.1%} of the folds' symbol-days have no row (at most {rule['most_symbol_days_missing']:.0%} is allowed)")
    if problems:
        raise ValueError("The folds are not covered: " + "; ".join(problems) + ". Nothing was scored.")

    windows = [(fold, days[0], days[-1]) for fold, days in folds]
    preds = walk_forward(rows, windows, HORIZON, feature_sets=MODELS, static_bases=STATIC)
    if sorted(preds["fold"].unique()) != [fold for fold, _ in folds]:
        raise ValueError(f"Forecasts came back for folds {sorted(preds['fold'].unique())}, not for all of {[fold for fold, _ in folds]}. Nothing was written.")
    result = {
        "folds": [[fold, str(start.date()), str(end.date())] for fold, start, end in windows],
        "rows_per_fold": {str(int(f)): int(n) for f, n in preds.groupby("fold").size().items()},
        "coverage": cover,
        "claims": {name: {"says": claim["says"], **score_claim(preds, claim["candidate"], claim["reference"])}
                   for name, claim in CLAIMS.items()},
        **(extra or {}),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "predictions.partial"
    preds.to_parquet(partial, index=False)
    with open(out_dir / "result.json", "x") as f:               # "x": never overwrites
        json.dump(result, f, indent=2)
    partial.replace(out_dir / "predictions.parquet")            # the forecasts get their name once the result is on disk
    return result


def _symbols(config: dict) -> list[str]:
    return [s for s in config["active_symbols_list"] if s not in NOT_IN_SECOND_SOURCE]


def _old_returns(config: dict) -> pd.DataFrame:
    returns = pd.read_parquet(Path(config["paths"]["canonical_dir"]) / "underlying_canonical.parquet", columns=["date", "symbol", "log_return"])
    return returns.assign(date=pd.to_datetime(returns["date"]))


def _input_files(config: dict, symbols: list[str]) -> dict[str, Path]:
    """Every data file the run reads from disk, keyed by a name that holds no path of this machine."""
    raw, canonical = Path(config["paths"]["raw_dir"]) / "option_chain.parquet", Path(config["paths"]["canonical_dir"])
    files = {f"raw/option_chain.parquet/{symbol}.parquet": raw / f"{symbol}.parquet" for symbol in symbols}
    files.update({f"canonical/{name}": canonical / name for name in ("underlying_canonical.parquet", "dropped_dates.csv")})
    return files


def _code_files() -> list[str]:
    """This script, every project module loaded with it, the configs and the pre-registration, as paths under the project folder."""
    loaded = {Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and any(folder in Path(path).resolve().parents for folder in (ROOT / "src", ROOT / "scripts")):
            loaded.add(Path(path).resolve())
    return sorted(str(path.relative_to(ROOT)) for path in loaded) + FROZEN_FILES


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(package) for name, package in PACKAGES.items()}}


def _log(name: str, what: str, **numbers) -> None:
    ledger.record(OUT_DIR / "run_log.json", {"name": name, "what": what, **numbers})


def _attempts() -> int:
    return sum(entry["name"] == "started" for entry in ledger.read(OUT_DIR / "run_log.json"))


def _already_run() -> bool:
    return (OUT_DIR / "result.json").exists() or any(entry.get("name") == "second holdout run" for entry in ledger.read(LEDGER))


def _development_panel(config: dict, symbols: list[str]) -> pd.DataFrame:
    """The panel of the symbols on development dates only, every chain cut to one expiry per band."""
    raw = Path(config["paths"]["raw_dir"]) / "option_chain.parquet"
    exclude = excluded_days(Path(config["paths"]["canonical_dir"]) / "dropped_dates.csv", symbols)
    returns = _old_returns(config)
    returns = returns[returns["date"] <= DEVELOPMENT_END + pd.Timedelta(days=45)]        # targets of the last development days
    window = (EXPIRY_BANDS[0][0], EXPIRY_BANDS[-1][1])
    return build_panel(symbols, lambda s: read_chain(raw / f"{s}.parquet", window, end=DEVELOPMENT_END), returns,
                       config["data"]["filters"], EXPIRY_BANDS, horizon=HORIZON, exclude=exclude, end=DEVELOPMENT_END,
                       valid_from=config["symbols"].get("symbol_valid_from"))


def freeze(args) -> None:
    config = load_config()
    symbols, attempts = _symbols(config), _attempts()
    if _already_run():
        raise SystemExit("The second holdout has already been run; the freeze cannot be rewritten.")
    if attempts and not args.refreeze:
        raise SystemExit(f"A run was started {attempts} time(s) after the freeze (see {OUT_DIR / 'run_log.json'}). "
                         "Freezing again needs --refreeze \"why\"; the reason is recorded.")
    bridge = json.loads(BRIDGE.read_text())
    if not bridge["second_minus_first"]["passes"]:
        raise SystemExit("The bridge check failed: implied vol differs between the sources. Nothing was frozen.")
    if [list(band) for band in EXPIRY_BANDS] != bridge["expiry_bands"]:
        raise SystemExit("The bridge check was run with other expiry bands than the code has now. Run it again; nothing was frozen.")

    # Dates and row counts of what is on disk after the development window: the calendar and the second source's gaps.
    old = _old_returns(config)
    old = old[old["symbol"].isin(symbols)]
    first_holdout = later_windows(old["date"].to_numpy(), DEVELOPMENT_END, TEST_SIZE, 28, 3)
    if first_holdout[-1][2] != FIRST_HOLDOUT_END:
        raise SystemExit(f"The first holdout ends {first_holdout[-1][2].date()} on disk, not {FIRST_HOLDOUT_END.date()}. Nothing was frozen.")
    on_disk = trading_days(CALENDAR[0], old["date"].max())
    try:
        check_days(old[old["date"] >= CALENDAR[0]], "symbol", on_disk, symbols, "prices on disk")
    except ValueError as error:
        raise SystemExit(f"The calendar the folds are fixed with does not match the trading days on disk. {error} Nothing was frozen.")
    raw = Path(config["paths"]["raw_dir"]) / "option_chain.parquet"
    listed = pd.concat([rows_per_day(raw / f"{s}.parquet", after=FIRST_SOURCE_END).rename("rows").rename_axis("date").reset_index().assign(symbol=s)
                        for s in symbols], ignore_index=True)
    if listed["rows"].max() >= ROW_LIMIT:
        raise SystemExit(f"A second-source day already on disk holds {listed['rows'].max()} rows, the API's limit: it may be cut short. Nothing was frozen.")
    gaps = coverage(listed, [(0, on_disk)], symbols)
    folds = holdout_folds()

    print(f"Building the development panel: {len(symbols)} symbols, one expiry per band {[list(b) for b in EXPIRY_BANDS]} ...")
    panel = _development_panel(config, symbols)
    development = load_test_windows(Path(args.folds_dir))
    rows = complete_rows(panel, MODELS).reset_index(drop=True)
    preds = walk_forward(rows, development, HORIZON, feature_sets=MODELS, static_bases=STATIC)

    claims = {}
    for name, claim in CLAIMS.items():
        truth = preds["target_rv"].to_numpy()
        loss_c = per_sample_qlike(preds[claim["candidate"]].to_numpy(), truth)
        loss_r = per_sample_qlike(preds[claim["reference"]].to_numpy(), truth)
        gain, se, p = gain_and_error(loss_c, loss_r, preds["date"].to_numpy())
        fold = preds["fold"].to_numpy()
        better = int((pd.Series(loss_c).groupby(fold).mean() < pd.Series(loss_r).groupby(fold).mean()).sum())
        claims[name] = {**claim, "development": {"rows": int(len(preds)), "folds": int(len(np.unique(fold))), "gain": gain, "se": se, "p": p,
                                                 "folds_better": f"{better}/{len(np.unique(fold))}"},
                        "three_fold_rule_on_development": pass_rates(preds, claim["candidate"], claim["reference"], size=FOLDS)}
        rule = claims[name]["three_fold_rule_on_development"]
        print(f"{name}: development gain {gain:+.4f} (se {se:.4f}, p {p:.4f}), {better}/{len(np.unique(fold))} folds. Three-fold rule on {rule['runs']} runs: "
              + ", ".join(f"{k} {v:.0%}" for k, v in rule["as_is"].items()) + "; with no effect: "
              + ", ".join(f"{k} {v:.0%}" for k, v in rule["if_no_effect"].items()))

    print("Hashing the code and the input files ...")
    now = datetime.datetime.now().isoformat(timespec="seconds")
    frozen = {
        "frozen_at": now,
        "what": "Claims, folds, inputs and code of the second holdout, fixed before any 2026 forecast is scored.",
        "claims": claims,
        "not_claimed": ["G3 (earnings flags at 5 days): H1 is INCONCLUSIVE, so it is not tested",
                        "the network", "the straddle trade", "anything using volume, open interest or expiries under 14 days"],
        "outcomes": {"CONFIRMED": "gain > 0 and |DM statistic| above the fixed-b critical value (20 lags)",
                     "CONSISTENT": "gain > 0 and better in at least 2 of the 3 folds", "NOT CONFIRMED": "anything else"},
        "calendar": {"market_holidays": list(MARKET_HOLIDAYS),
                     "folds": [[fold, str(days[0].date()), str(days[-1].date())] for fold, days in folds],
                     "rule": f"{FOLDS} back-to-back windows of {TEST_SIZE} trading days, the first starting on the first trading day after {FIRST_HOLDOUT_END.date()}",
                     "chains_to": str(folds[-1][1][-1].date()), "prices_to": str(last_target_day(folds).date()),
                     "checked": f"equal to the trading days on disk from {on_disk[0].date()} to {on_disk[-1].date()}; the first holdout ends {FIRST_HOLDOUT_END.date()}"},
        "coverage_rule": {**COVERAGE_RULE,
                          "says": "The folds are not scored if a larger share of their symbol-days has no row, or a fold day has rows for a smaller share of the symbols.",
                          "measured_on_the_second_source_days_on_disk": {
                              "from": str(on_disk[0].date()), "to": str(on_disk[-1].date()), "symbol_days": gaps["symbol_days"], "missing": len(gaps["missing"]),
                              "share_missing": gaps["share_missing"], "fewest_symbols_on_a_day": gaps["fewest_symbols_on_a_day"],
                              "most_rows_in_a_day": int(listed["rows"].max()), "row_limit": ROW_LIMIT}},
        "pipeline": {
            "symbols": symbols, "horizon": HORIZON, "models": MODELS, "level_constant_for": STATIC,
            "expiry_bands": {"bands": [list(band) for band in EXPIRY_BANDS],
                             "rule": "per day, the expiry closest to each band's centre (first, last, centre in calendar days); every other expiry is dropped",
                             "share_of_second_source_expiries_kept_in_the_bridge_quarter": bridge["share_of_second_source_expiries_kept_by_the_rule"]},
            "training": f"expanding; every row dated at least {HORIZON + 1} trading days before the test window, the first holdout's days included",
            "scoring": "second_holdout.score_claim: power.triple_outcomes with 20 lags on the three folds as one run",
            "chains": "raw/option_chain.parquet (first source to 2025-12-16, the second source after it, to 2026-03-20), then the second "
                      "source's day files to the last fold day; all cut to one expiry per band",
            "prices": "canonical log returns to 2026-03-19, then log returns of Yahoo Finance adjusted closes to the last target day",
        },
        "already_on_disk": "Option chains to 2026-03-20 and prices to 2026-03-19 were downloaded for V6 in March 2026. No forecast dated after 2026-01-22 has been scored.",
        "price_tolerance": PRICE_TOLERANCE,
        "bridge": {**{k: bridge["second_minus_first"][k] for k in ("symbol_days", "mean_difference", "mean_absolute_difference", "passes")},
                   "first_source_cut_to_bands_minus_uncut_mean_absolute": bridge["first_thinned_minus_first_whole"]["mean_absolute_difference"]},
        "deviations_from_the_preregistration": DEVIATIONS,
        "deviations": len(DEVIATIONS),
        "versions": _versions(),
        "hashes": {"code": hash_files(ROOT, _code_files()), "bridge": hash_file(BRIDGE),
                   "inputs": {name: hash_file(path) for name, path in _input_files(config, symbols).items()},
                   "development_panel": hash_table(panel)},
    }
    if attempts:
        frozen["refrozen"] = {"at": now, "reason": args.refreeze, "run_attempts_before": attempts}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_DIR / "development_predictions.parquet", index=False)
    with open(OUT_DIR / "freeze.json", "w") as f:
        json.dump(frozen, f, indent=2)
    ledger.record(LEDGER, {
        "name": "second holdout frozen again" if attempts else "second holdout frozen", "hypothesis": "second holdout",
        "freeze_sha256": hash_file(OUT_DIR / "freeze.json"),
        "what": "Claims G1 and G2, the folds' dates, the coverage rule, the pipeline and the hashes of its code and input files written to "
                "runs/liquid_core_v7_holdout/freeze.json. Development forecasts only; of later data, dates and row counts."
                + (f" Frozen again after {attempts} started run(s): {args.refreeze}" if attempts else ""),
        "numbers": {name: {"development_gain": c["development"]["gain"], "p": c["development"]["p"]} for name, c in claims.items()},
        "verdict": "frozen"})
    print(f"Saved: {OUT_DIR / 'freeze.json'}")


def _download_and_score(config: dict, frozen: dict, folds: list[tuple], args, attempt: int) -> dict:
    symbols = frozen["pipeline"]["symbols"]
    v7_dir = Path(config["paths"]["data_dir"]).parent / "liquid_core_v7"
    chains_to, prices_to = folds[-1][1][-1], last_target_day(folds)

    old = _old_returns(config)
    old = old[old["symbol"].isin(symbols)]
    last_old = old["date"].max()             # every symbol has a return on every trading day on disk: checked at the freeze, hashed since
    tickers, skipped = SymbolMap(overrides_from_config=config["symbols"].get("symbol_overrides"), exclude=config["symbols"].get("exclude")).resolve_all(symbols)
    print(f"Prices {last_old.date()} -> {prices_to.date()} from Yahoo Finance ...")
    day_after = (prices_to + pd.Timedelta(days=1)).strftime("%Y-%m-%d")                       # the downloader's end day is exclusive
    fetched, failed = fetch_underlying(list(tickers.values()), "2025-12-01", day_after, cache_dir=v7_dir / "raw" / "underlying")
    if failed or skipped:
        raise SystemExit(f"No prices for {list(failed) + list(skipped)}. Nothing was scored.")
    by_ticker = {ticker: symbol for symbol, ticker in tickers.items()}
    new_prices = pd.concat([table.assign(symbol=by_ticker[ticker])[["date", "symbol", "adj_close"]] for ticker, table in fetched.items()], ignore_index=True)
    new_prices["date"] = pd.to_datetime(new_prices["date"])
    try:
        check_days(new_prices, "symbol", trading_days(last_old, prices_to), symbols, "prices")
    except ValueError as error:
        raise SystemExit(f"{error} Nothing was scored.")
    try:
        returns, price_check = splice_returns(old, new_prices)
    except ValueError as error:
        raise SystemExit(f"{error} Nothing was scored.")
    print(f"   {price_check['overlap_days']} shared symbol-days, largest difference {price_check['largest_difference']:.2e}")
    if price_check["largest_difference"] > frozen["price_tolerance"]:
        raise SystemExit(f"The two price downloads differ by up to {price_check['largest_difference']:.4f} on a shared day "
                         f"(allowed: {frozen['price_tolerance']}). Nothing was scored.")
    prices = {"to": str(prices_to.date()), "sha256": hash_table(new_prices), **price_check}
    _log("prices", f"Attempt {attempt}: prices downloaded and joined to the returns on disk.", attempt=attempt, **prices)

    raw = Path(config["paths"]["raw_dir"]) / "option_chain.parquet"
    last_raw = {s: rows_per_day(raw / f"{s}.parquet", after=FIRST_SOURCE_END).index.max() for s in symbols}
    start = (min(last_raw.values()) + pd.Timedelta(days=1)).date()
    expected = trading_days(start, chains_to)
    commits = {"before": head_commit()}
    print(f"Option chains {start} -> {chains_to.date()} from DoltHub (commit {commits['before']}) ...")
    step = lambda done, total, symbol, day, cached: (done % 200 == 0 or done == total) and print(f"   {done}/{total} symbol-days", flush=True)
    recent = fetch_chain_days(symbols, str(start), str(chains_to.date()), v7_dir / "dolt_days", progress=step, workers=args.workers,
                              batch_days=args.batch_days, expect_rows_on=expected)
    commits["after"] = head_commit()
    if recent.empty:
        raise SystemExit("The second source returned no rows. Nothing was scored.")
    per_symbol_day = recent.groupby(["act_symbol", "date"]).size()
    chains = {"raw_files_end": str(max(last_raw.values()).date()), "downloaded_from": str(start), "downloaded_to": str(chains_to.date()),
              "downloaded_symbol_days": int(len(per_symbol_day)),
              "missing_symbol_days": [list(pair) for pair in holes(recent, "act_symbol", expected, symbols)],
              "rows_per_symbol_day": {"fewest": int(per_symbol_day.min()), "median": float(per_symbol_day.median()), "most": int(per_symbol_day.max())},
              "share_of_downloaded_expiries_kept_by_the_rule": share_kept(recent)}
    _log("chains", f"Attempt {attempt}: option chains downloaded.", attempt=attempt, commits=commits,
         symbol_days=chains["downloaded_symbol_days"], missing_symbol_days=len(chains["missing_symbol_days"]))
    # Day files saved by an earlier attempt are read again, not fetched: name every state of the source they came from.
    commits["every_attempt"] = [{"attempt": entry["attempt"], **entry["commits"]}
                                for entry in ledger.read(OUT_DIR / "run_log.json") if entry["name"] == "chains"]

    exclude = excluded_days(Path(config["paths"]["canonical_dir"]) / "dropped_dates.csv", symbols)
    window = (EXPIRY_BANDS[0][0], EXPIRY_BANDS[-1][1])
    panel = build_panel(symbols, lambda s: join_chains(read_chain(raw / f"{s}.parquet", window), recent, s), returns, config["data"]["filters"],
                        EXPIRY_BANDS, horizon=HORIZON, exclude=exclude, valid_from=config["symbols"].get("symbol_valid_from"))
    if hash_table(panel[panel["date"] <= DEVELOPMENT_END]) != frozen["hashes"]["development_panel"]:
        raise SystemExit("The development part of the panel built for the run is not the frozen development panel. Nothing was scored.")
    extra = {"attempt": attempt, "frozen_at": frozen["frozen_at"], "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
             "second_source_commit": commits, "prices": prices, "chains": chains,
             "panel": {"rows": int(len(panel)), "last_day": str(panel["date"].max().date()),
                       "last_day_with_target": str(panel.loc[panel["target_rv"].notna(), "date"].max().date())}}
    try:
        return run_once(panel, folds, OUT_DIR, symbols, extra=extra)          # COVERAGE_RULE, which run() has checked is the frozen one
    except ValueError as error:
        raise SystemExit(str(error))


def run(args) -> None:
    config = load_config()
    if _already_run():
        raise SystemExit(f"The second holdout has already been run (see {OUT_DIR / 'result.json'} and the ledger). It is run once.")
    if not (OUT_DIR / "freeze.json").exists():
        raise SystemExit(f"There is no freeze at {OUT_DIR / 'freeze.json'}: run `freeze` first.")
    frozen = json.loads((OUT_DIR / "freeze.json").read_text())

    # Nothing is downloaded until every one of these passes.
    anchors = [entry.get("freeze_sha256") for entry in ledger.read(LEDGER) if entry.get("name", "").startswith("second holdout frozen")]
    if not anchors or anchors[-1] != hash_file(OUT_DIR / "freeze.json"):
        raise SystemExit(f"{OUT_DIR / 'freeze.json'} is not the file the last freeze wrote (its hash is in the ledger). "
                         "A freeze is changed only by `freeze`. Nothing was run.")
    check_freeze(frozen, ROOT)
    if {key: frozen["coverage_rule"].get(key) for key in COVERAGE_RULE} != COVERAGE_RULE:
        raise SystemExit("The frozen coverage rule is not the one in the frozen script. Nothing was run.")
    if frozen["price_tolerance"] != PRICE_TOLERANCE:
        raise SystemExit("The frozen price tolerance is not the one in the frozen script. Nothing was run.")
    symbols, folds = frozen["pipeline"]["symbols"], holdout_folds()
    if [list(band) for band in EXPIRY_BANDS] != frozen["pipeline"]["expiry_bands"]["bands"]:
        raise SystemExit("The expiry bands in the code are not the frozen ones. Nothing was run.")
    if _symbols(config) != symbols:
        raise SystemExit(f"The configured symbols {_symbols(config)} are not the frozen ones {symbols}. Nothing was run.")
    if [[fold, str(days[0].date()), str(days[-1].date())] for fold, days in folds] != frozen["calendar"]["folds"]:
        raise SystemExit("The folds the calendar gives are not the frozen ones. Nothing was run.")
    if hash_file(BRIDGE) != frozen["hashes"]["bridge"]:
        raise SystemExit("The bridge report changed after the freeze. Nothing was run.")
    changed = [name for name, path in _input_files(config, symbols).items()
               if not path.exists() or hash_file(path) != frozen["hashes"]["inputs"].get(name)]
    if changed:
        raise SystemExit("These input files changed after the freeze: " + ", ".join(changed) + ". Nothing was run.")
    other = {name: f"{frozen['versions'].get(name)} at the freeze, {now} now" for name, now in _versions().items() if frozen["versions"].get(name) != now}
    if other:
        raise SystemExit(f"Package versions changed after the freeze: {other}. Nothing was run.")
    print("Frozen code, configs, input files and package versions are unchanged.")

    attempt = _attempts() + 1
    _log("started", f"Attempt {attempt}: every frozen check passed; the downloads begin.", attempt=attempt, frozen_at=frozen["frozen_at"],
         freeze_sha256=anchors[-1])
    ledger.record(LEDGER, {"name": "second holdout run started", "hypothesis": "second holdout",
                           "what": f"Attempt {attempt} at the one run of the second holdout: frozen checks passed, downloads begin. "
                                   "Its progress is in runs/liquid_core_v7_holdout/run_log.json.", "verdict": "started"})
    try:
        result = _download_and_score(config, frozen, folds, args, attempt)
    except BaseException as error:
        _log("stopped", f"Attempt {attempt} stopped before a result was written: {type(error).__name__}: {error}")
        raise

    for name, row in result["claims"].items():
        print(f"{name}: QLIKE {row['qlike_candidate']:.4f} vs {row['qlike_reference']:.4f}, gain {row['gain']:+.4f}, DM {row['dm_stat']:.2f} "
              f"(critical {row['critical_value']:.2f}), folds {row['folds_better']} -> {row['outcome']}")
    ledger.record(LEDGER, {
        "name": "second holdout run", "hypothesis": "second holdout",
        "what": f"Folds {result['folds'][0][0]} to {result['folds'][-1][0]} ({result['folds'][0][1]} to {result['folds'][-1][2]}) scored once on the frozen claims.",
        "numbers": {name: {k: row[k] for k in ("gain", "dm_stat", "critical_value", "folds_better")} for name, row in result["claims"].items()},
        "verdict": ", ".join(f"{name} {row['outcome']}" for name, row in result["claims"].items())})
    _log("scored", f"Attempt {attempt}: the folds were scored and result.json was written.")
    print(f"Saved: {OUT_DIR / 'result.json'}")


def main():
    parser = argparse.ArgumentParser(description="V7: freeze, then run once, the second holdout")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("freeze", help="Write freeze.json from development forecasts")
    one.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json (the development test windows)")
    one.add_argument("--refreeze", metavar="WHY", help="After a run was started: the reason the freeze is rewritten (recorded)")
    one.set_defaults(action=freeze)
    two = commands.add_parser("run", help="Download the 2026 data and score the frozen claims, once")
    two.add_argument("--workers", type=int, default=4, help="Option-chain requests in flight at once")
    two.add_argument("--batch-days", type=int, default=4, help="Days of one symbol asked for in one request")
    two.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
