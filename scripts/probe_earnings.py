"""
Cheap probe: does knowing the earnings calendar improve the linear forecast?

The earlier probes rearranged price history and implied vol and found nothing
(scripts/probe_improvements.py). The earnings calendar is information of a different
kind: a single stock's largest move of the quarter falls on a day that is known in
advance, and no price history can say whether that day lies inside the next 21.

    har            HAR terms only (price history)
    har_earn       + earnings flags (data/earnings.py): a reaction day in the next 21
                   sessions, in the last 5, in the last 21
    har_iv         HAR + 21-day implied vol (the V6 anchor without its level shift)
    har_iv_earn    + the same flags
    har_iv_earn_x  + flag x level terms, so the weights on implied vol and on trailing
                   vol may differ around earnings

`har_earn` against `har` asks whether the flags carry information at all.
`har_iv_earn` against `har_iv` asks whether they carry any that option prices do not
already contain. "+static" adds the V6-style level shift fitted on the training fold.

The flags use the dates the announcements were actually made on, which a forecaster
would know only approximately three weeks ahead. That favours the flags, so a result
of "no gain" is safe; a gain would need a re-run with expected dates.

Earnings dates come from Yahoo Finance through yfinance (`--fetch`), for the single
stocks only; the ETFs have none. They are saved next to the results and read from
there afterwards. Models are refit per fold on the same development test windows and
with the same purge as the other probes. Only development forecasts are produced.

Usage:
    python scripts/probe_earnings.py --folds-dir runs/liquid_core_v6/outputs --fetch
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_improvements import _records, _show, score_table, walk_forward  # noqa: F401  (walk_forward is used by the tests)
from probe_surface_factors import build_panel, load_test_windows
from volregime.data.earnings import EARNINGS_COLUMNS, earnings_flags, reaction_days
from volregime.data.surface_factors import TRAILING_RV_COLUMNS
from volregime.portfolio.backtest_io import load_ohlcv
from volregime.utils.config import load_config

HAR = TRAILING_RV_COLUMNS
INTERACTIONS = ["earn_next_x_iv", "earn_past21_x_rv"]
FEATURE_SETS = {
    "har": HAR,
    "har_earn": HAR + EARNINGS_COLUMNS,
    "har_iv": HAR + ["log_iv21"],
    "har_iv_earn": HAR + ["log_iv21"] + EARNINGS_COLUMNS,
    "har_iv_earn_x": HAR + ["log_iv21"] + EARNINGS_COLUMNS + INTERACTIONS,
}
STATIC_BASES = ["har_iv", "har_iv_earn"]
ETFS = {"SPY", "QQQ", "IWM"}
COVID_DAY = pd.Timestamp("2020-03-16")


def fetch_earnings(symbols: list[str]) -> pd.DataFrame:
    """Announcement times from Yahoo Finance, in New York time: [symbol, announced]."""
    import yfinance as yf

    parts = []
    for symbol in symbols:
        table = None
        for _ in range(3):
            try:
                table = yf.Ticker(symbol).get_earnings_dates(limit=100)
                break
            except Exception as error:                               # the endpoint fails now and then; try again
                print(f"  {symbol}: {type(error).__name__}, retrying")
                time.sleep(3)
        if table is None or table.empty:
            raise RuntimeError(f"No earnings dates for {symbol}")
        announced = table.index.tz_convert("America/New_York").tz_localize(None)
        parts.append(pd.DataFrame({"symbol": symbol, "announced": announced}))
        time.sleep(1)
    out = pd.concat(parts, ignore_index=True).drop_duplicates()
    return out.sort_values(["symbol", "announced"]).reset_index(drop=True)


def add_earnings_flags(panel: pd.DataFrame, bars: dict[str, pd.DataFrame], earnings: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Add EARNINGS_COLUMNS to [date, symbol] rows, each symbol from its own announcements and trading days.

    A symbol with no announcements (an ETF) gets zeros. Rows keep their order.
    """
    out = panel.copy()
    for column in EARNINGS_COLUMNS:
        out[column] = 0.0
    announced = {symbol: rows["announced"] for symbol, rows in earnings.groupby("symbol")}
    for symbol, rows in out.groupby("symbol"):
        if symbol not in announced:
            continue
        calendar = bars[symbol].index
        flags = earnings_flags(rows["date"], calendar, reaction_days(announced[symbol], calendar), horizon)
        out.loc[rows.index, EARNINGS_COLUMNS] = flags.to_numpy()
    return out


def add_interactions(panel: pd.DataFrame) -> pd.DataFrame:
    """Flag x level terms: implied vol when earnings are ahead, trailing 21-day vol when they are just behind."""
    return panel.assign(
        earn_next_x_iv=panel["earn_next"] * panel["log_iv21"],
        earn_past21_x_rv=panel["earn_past21"] * panel["log_rv21"],
    )


def error_by_group(preds: pd.DataFrame, models: list[str], flag: str) -> pd.DataFrame:
    """Per value of `flag`: row count, mean target, and each model's mean log error (forecast - target)."""
    errors = pd.DataFrame({m: preds[m] - preds["target_rv"] for m in models})
    groups = preds[flag].to_numpy()
    out = errors.groupby(groups).mean()
    out.insert(0, "target_rv", preds["target_rv"].groupby(groups).mean())
    out.insert(0, "rows", errors.groupby(groups).size())
    return out


def last_fold_weights(panel: pd.DataFrame, windows, horizon: int, names: list[str]) -> pd.DataFrame:
    """Coefficients of the models as fitted for the last test window (same training rows as walk_forward)."""
    dates = np.unique(panel["date"].to_numpy())
    first_test = int(np.searchsorted(dates, np.datetime64(windows[-1][1])))
    train = panel[panel["date"] <= dates[max(first_test - (horizon + 1), 0)]]
    rows = {}
    for name in names:
        model = LinearRegression().fit(train[FEATURE_SETS[name]], train["target_rv"])
        rows[name] = dict(zip(FEATURE_SETS[name], model.coef_))
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(description="Probe: earnings-calendar flags on top of HAR and HAR + implied vol")
    parser.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json (the development test windows)")
    parser.add_argument("--fetch", action="store_true", help="Download the earnings dates (otherwise read --earnings-file)")
    parser.add_argument("--earnings-file", default=None, help="Default: <output-dir>/earnings_dates.parquet")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config()
    horizon = int(config["data"]["targets"]["forward_horizon"])
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "runs" / "probe_earnings"
    out_dir.mkdir(parents=True, exist_ok=True)
    earnings_file = Path(args.earnings_file) if args.earnings_file else out_dir / "earnings_dates.parquet"

    print("Loading the samples ...")
    panel = build_panel(config)
    symbols = sorted(panel["symbol"].unique())
    stocks = [s for s in symbols if s not in ETFS]
    bars = load_ohlcv(config["paths"]["raw_dir"], symbols)

    if args.fetch:
        print(f"Fetching earnings dates for {len(stocks)} stocks from Yahoo Finance ...")
        fetch_earnings(stocks).to_parquet(earnings_file, index=False)
    earnings = pd.read_parquet(earnings_file)
    events = pd.DataFrame({
        "announcements": earnings.groupby("symbol").size(),
        "first": earnings.groupby("symbol")["announced"].min().dt.date,
        "after_close": earnings.groupby("symbol")["announced"].agg(lambda t: int((t.dt.hour >= 16).sum())),
    })
    print(events.to_string())

    panel = add_interactions(add_earnings_flags(panel, bars, earnings, horizon))
    needed = sorted({c for feats in FEATURE_SETS.values() for c in feats}) + ["target_rv"]
    n_all = len(panel)
    panel = panel.dropna(subset=needed).reset_index(drop=True)
    print(f"Panel: {len(panel):,} complete rows of {n_all:,}")

    windows = load_test_windows(Path(args.folds_dir))
    preds = walk_forward(panel, windows, horizon, feature_sets=FEATURE_SETS, static_bases=STATIC_BASES)
    stock_rows = preds[preds["symbol"].isin(stocks)].reset_index(drop=True)
    covid_fold = next((f for f, start, end in windows if start <= COVID_DAY <= end), None)
    print(f"Development: {len(preds):,} rows in {preds['fold'].nunique()} folds ({len(stock_rows):,} on single stocks); "
          f"earnings ahead on {stock_rows['earn_next'].mean():.1%} of the single-stock rows")

    comparisons = [
        ("price history only", ["har", "har_earn"], "har"),
        ("with implied vol", ["har_iv", "har_iv_earn", "har_iv_earn_x"], "har_iv"),
        ("with implied vol and the level shift", ["har_iv+static", "har_iv_earn+static"], "har_iv+static"),
    ]
    tables = {}
    for scope, rows in (("all rows", preds), ("single stocks", stock_rows)):
        for title, models, reference in comparisons:
            table, _ = score_table(rows, models, reference, exclude_fold=covid_fold)
            _show(f"{scope}: {title} (reference {reference})", table)
            tables[f"{scope}: {title}"] = _records(table)

    shown = ["har", "har_earn", "har_iv", "har_iv_earn"]
    groups = {flag: error_by_group(stock_rows, shown, flag) for flag in ("earn_next", "earn_past5")}
    for flag, table in groups.items():
        _show(f"Single stocks: mean log error (forecast - target) by {flag}", table)

    weights = last_fold_weights(panel, windows, horizon, ["har_earn", "har_iv_earn"])
    _show("Weights in the last fold's fit", weights[[c for c in ["log_rv21", "log_iv21"] + EARNINGS_COLUMNS if c in weights]])

    keep = ["date", "symbol", "fold", "target_rv"] + EARNINGS_COLUMNS + [c for c in preds.columns if c.startswith("har")]
    preds[keep].to_parquet(out_dir / "predictions.parquet", index=False)
    report = {
        "horizon": horizon,
        "rows": {"development": int(len(preds)), "single_stocks": int(len(stock_rows)),
                 "share_single_stock_rows_with_earnings_ahead": float(stock_rows["earn_next"].mean())},
        "announcements": {s: {"count": int(r["announcements"]), "first": str(r["first"]), "after_close": int(r["after_close"])}
                          for s, r in events.iterrows()},
        "covid_fold": covid_fold,
        "note": "qlike and log_mse: lower is better. mean_log_err = forecast - target in logs. dm_stat is against the "
                "table's reference; negative = better. Flags use the actual announcement dates.",
        "tables": tables,
        "mean_log_error_by_group_single_stocks": {flag: _records(table) for flag, table in groups.items()},
        "last_fold_weights": _records(weights),
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_dir}/report.json, predictions.parquet, earnings_dates.parquet")


if __name__ == "__main__":
    main()
