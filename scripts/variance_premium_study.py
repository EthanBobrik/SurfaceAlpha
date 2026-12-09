"""
Variance-premium study: does trading the volatility forecast against implied vol make money?

The forecast evaluation (QLIKE) says how close a forecast is to realised vol. This asks a
different question: is the gap between the forecast and what options already price worth
anything? For every development forecast the study opens one at-the-money straddle the
next trading day at the closing bid/ask, hedges it daily and holds it to expiry
(portfolio/variance_premium.py), then compares books that differ only in which straddles
are bought and which are sold:

    short_all       sell every straddle. Uses no forecast: this is the premium anyone can collect.
    sign            buy where the forecast is above implied vol, sell where it is below.
    cross_section   each day buy the names whose forecast is highest relative to implied vol
                    and sell the lowest, half the weight on each side. Flat in overall vol.

Forecasts: the V6 network, its linear anchor, HAR on price history only, trailing 21-day
vol (the classic realised-minus-implied signal), and `oracle` = the vol that was actually
realised (an upper bound, not a forecast). Implied vol is the 21-day at-the-money level
the forecasts themselves see (log_iv21), on the forecast day.

Costs, from nothing to the most the quotes allow. A straddle held to expiry pays the
option spread once; the hedge pays on every dollar of stock it trades.

    none     trade at the mid, hedge for free
    low      half of the quoted half-spread (effective option spreads are usually well
             inside the quotes) and 1 bp per hedge trade
    medium   half of the quoted half-spread and 7 bps per hedge trade (the stock cost
             the overlay backtest uses: 5 commission + 2 slippage)
    high     the whole quoted half-spread and 7 bps per hedge trade

The rules, the contract choice and none / medium / high were fixed before the first run.
`low` was added after it: the hedge trades about 2.7 times the stock's value over a
month, so 7 bps on the hedge alone costs 3% of the premium, more than the option
spread, and a stock cost meant for a monthly rebalance overstates what hedging these
names costs. Nothing else was changed after seeing results, and nothing is tuned.
Only the development forecasts are read; the holdout run is not touched.

Usage:
    DATA_DIR=... python scripts/variance_premium_study.py \
        --predictions-dir runs/liquid_core_v6/outputs/predictions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.evaluation.stat_tests import block_bootstrap_sharpe_diff, diebold_mariano
from volregime.portfolio.backtest_io import load_ohlcv, load_predictions
from volregime.portfolio.variance_premium import (
    RULES, build_trades, cohort_pnl, daily_pnl, positions, rank_ic, select_straddles,
)
from volregime.utils.config import load_config

FORECASTS = {
    "v6_model": "rv_pred",
    "v6_anchor": "rv_anchor",
    "har_rv": "har_rv_adj",
    "trailing_rv": "persistence",
    "oracle": "target_rv",
}
COSTS = {"none": (0.0, 0.0), "low": (0.5, 1.0), "medium": (0.5, 7.0), "high": (1.0, 7.0)}   # (share of the quoted half-spread, bps per hedge trade)
TARGET_DAYS, TOLERANCE_DAYS, MAX_STRIKE_GAP = 30, 7, 0.025
HAC_LAGS = 28            # a cohort is open for up to 27 trading days after its forecast
_NS = "datetime64[ns]"


def load_chain(
    path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    target_days: int = TARGET_DAYS,
    tolerance_days: int = TOLERANCE_DAYS,
    max_strike_gap: float = MAX_STRIKE_GAP,
) -> pd.DataFrame:
    """The part of the option chain a straddle could come from: quote days in [start, end], expiries and strikes in band."""
    lo, hi = target_days - tolerance_days, target_days + tolerance_days
    wanted = (
        (pc.field("date") >= start.date()) & (pc.field("date") <= end.date())
        & (pc.field("tau") >= (lo - 0.5) / 365.0) & (pc.field("tau") <= (hi + 0.5) / 365.0)
        & (pc.field("moneyness") >= 1.0 - max_strike_gap - 1e-9) & (pc.field("moneyness") <= 1.0 + max_strike_gap + 1e-9)
    )
    columns = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "spot"]
    chain = ds.dataset(str(path)).to_table(filter=wanted, columns=columns).to_pandas()
    chain = chain.rename(columns={"act_symbol": "symbol"})
    chain["date"] = pd.to_datetime(chain["date"]).astype(_NS)
    chain["expiration"] = pd.to_datetime(chain["expiration"]).astype(_NS)
    return chain


def forecast_gaps(preds: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """
    Forecast log vol minus implied log vol, one column per forecast, in the row order of `preds`.

    A row that lacks implied vol or any one forecast has no gap at all, so every forecast
    is judged on the same trades.
    """
    implied = factors[["date", "symbol", "log_iv21"]].drop_duplicates(["date", "symbol"])
    merged = preds[["date", "symbol"] + list(FORECASTS.values())].merge(implied, on=["date", "symbol"], how="left", validate="one_to_one")
    gaps = merged[["date", "symbol"]].copy()
    for name, column in FORECASTS.items():
        gaps[name] = merged[column].astype("float64") - merged["log_iv21"]
    incomplete = gaps[list(FORECASTS)].isna().any(axis=1)
    gaps.loc[incomplete, list(FORECASTS)] = np.nan
    return gaps


def strategy_stats(cohort: pd.Series, daily: pd.Series, lags: int = HAC_LAGS) -> dict:
    """
    Summary of one book.

    Args:
        cohort: net P&L of the trades opened for each forecast day (per unit of premium or vega)
        daily:  net P&L of the whole book on each calendar day

    Returns:
        cohorts, mean_pct (average per cohort, in %), t_stat / p_value of that average
        (HAC over `lags` days: neighbouring cohorts overlap), hit_rate, worst_pct, and the
        annualised sharpe of the daily series.
    """
    t_stat, p_value = diebold_mariano(cohort.to_numpy(), np.zeros(len(cohort)), h=lags)
    spread = daily.std()
    return {
        "cohorts": int(len(cohort)),
        "mean_pct": float(100.0 * cohort.mean()),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "hit_rate": float((cohort > 0).mean()),
        "worst_pct": float(100.0 * cohort.min()),
        "sharpe": float(daily.mean() / spread * np.sqrt(252.0)) if spread > 0 else 0.0,
    }


def _with_hedge_bps(trades: pd.DataFrame, daily: pd.DataFrame, bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`hedge_cost` is the cost at 1 bp per hedge trade; it is linear in the rate."""
    return trades.assign(hedge_cost=bps * trades["hedge_cost"]), daily.assign(hedge_cost=bps * daily["hedge_cost"])


def run_books(trades: pd.DataFrame, daily: pd.DataFrame, gaps: pd.DataFrame, unit: str = "premium", forecasts=FORECASTS):
    """
    Every book (forecast x rule x cost level).

    Args:
        trades, daily: output of build_trades with hedge_cost_bps=1 (COSTS sets the rate per level)
        gaps:          one row per trade, one column per forecast in `forecasts` (forecast_gaps)

    Returns:
        books:  {book name: weight of each trade} — names are "short_all" and "<forecast>/<rule>"
        stats:  {book name: {cost level: strategy_stats}}
        series: {(book name, cost level): daily P&L}
    """
    dates = trades["signal_date"].to_numpy()
    have_gap = gaps[next(iter(forecasts))].notna().to_numpy()
    books = {"short_all": positions(dates, np.where(have_gap, 0.0, np.nan), "short_all")}
    for name in forecasts:
        for rule in RULES[1:]:
            books[f"{name}/{rule}"] = positions(dates, gaps[name].to_numpy(), rule)

    stats, series = {}, {}
    for book, weights in books.items():
        stats[book] = {}
        invested = pd.Series(np.abs(weights)).groupby(dates).sum() > 0     # days the book holds nothing are not cohorts
        for level, (fraction, hedge_bps) in COSTS.items():
            t, d = _with_hedge_bps(trades, daily, hedge_bps)
            cohort = cohort_pnl(t, weights, fraction, unit)
            cohort = cohort[invested.reindex(cohort.index).to_numpy()]
            day = daily_pnl(t, d, weights, fraction, unit)
            stats[book][level] = strategy_stats(cohort, day)
            series[(book, level)] = day
    return books, stats, series


def _table(stats: dict, level: str) -> pd.DataFrame:
    rows = {book: by_level[level] for book, by_level in stats.items()}
    return pd.DataFrame(rows).T[["mean_pct", "t_stat", "p_value", "hit_rate", "worst_pct", "sharpe"]].round(3)


def main():
    parser = argparse.ArgumentParser(description="Variance-premium study: hedged straddles on the forecast gap")
    parser.add_argument("--predictions-dir", required=True, help="Development predictions (fold_*_test_preds.parquet)")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config()
    canonical = Path(config["paths"]["canonical_dir"])
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "runs" / "variance_premium"

    print("Loading forecasts, implied vol and prices ...")
    preds = load_predictions(args.predictions_dir, with_baselines=True)
    preds["date"] = preds["date"].astype(_NS)
    factors = pd.read_parquet(canonical / "surface_factors.parquet", columns=["date", "symbol", "log_iv21"])
    factors["date"] = pd.to_datetime(factors["date"]).astype(_NS)
    gaps_by_signal = forecast_gaps(preds, factors)
    symbols = sorted(preds["symbol"].unique())
    bars = load_ohlcv(config["paths"]["raw_dir"], symbols)
    closes = {s: b["close"].set_axis(b.index.astype(_NS)) for s, b in bars.items() if s in symbols}
    first, last = preds["date"].min(), preds["date"].max()
    print(f"Forecasts: {len(preds):,} rows, {len(symbols)} symbols, {first.date()} -> {last.date()}")

    print("Reading the option chain ...")
    chain = load_chain(canonical / "options_canonical.parquet", first, last + pd.Timedelta(days=10))
    straddles = select_straddles(chain, TARGET_DAYS, TOLERANCE_DAYS, MAX_STRIKE_GAP)
    print(f"Chain rows in band: {len(chain):,}; straddles: {len(straddles):,}")

    trades, daily = build_trades(preds[["date", "symbol"]], straddles, closes, hedge_cost_bps=1.0)
    gaps = trades[["signal_date", "symbol"]].merge(
        gaps_by_signal.rename(columns={"date": "signal_date"}), on=["signal_date", "symbol"], how="left", validate="one_to_one")
    complete = gaps[list(FORECASTS)].notna().all(axis=1).to_numpy()
    print(f"Trades: {len(trades):,} of {len(preds):,} forecasts ({int(complete.sum()):,} with implied vol and every forecast)")

    used = trades[complete]
    universe = {
        "forecasts": int(len(preds)),
        "trades": int(len(trades)),
        "trades_used": int(complete.sum()),
        "first_signal": str(used["signal_date"].min().date()),
        "last_signal": str(used["signal_date"].max().date()),
        "last_expiry": str(used["expiry_date"].max().date()),
        "median_calendar_days": float((used["expiration"] - used["entry_date"]).dt.days.median()),
        "median_trading_days": float(used["n_days"].median()),
        "median_implied_vol": float(used["sigma"].median()),
        "median_premium_pct_of_spot": float(100 * (used["premium"] / used["spot"]).median()),
        "median_half_spread_pct_of_premium": float(100 * (used["half_spread"] / used["premium"]).median()),
        "mean_half_spread_pct_of_premium": float(100 * (used["half_spread"] / used["premium"]).mean()),
        "mean_hedge_turnover_over_spot": float((used["hedge_cost"] / 1e-4 / used["spot"]).mean()),
        "mean_hedge_cost_pct_of_premium_per_bp": float(100 * (used["hedge_cost"] / used["premium"]).mean()),
    }
    universe["mean_cost_pct_of_premium"] = {
        level: float(fraction * universe["mean_half_spread_pct_of_premium"] + bps * universe["mean_hedge_cost_pct_of_premium_per_bp"])
        for level, (fraction, bps) in COSTS.items()
    }
    print("\n== Trades ==")
    for key, value in universe.items():
        print(f"  {key:40s} {value}")

    # ── what the long straddle made, before costs: the premium itself ──
    long_return = (trades["gross"] / trades["premium"]).where(complete)
    by_symbol = pd.DataFrame({
        "trades": long_return.groupby(trades["symbol"]).count(),
        "long_return_pct": 100 * long_return.groupby(trades["symbol"]).mean(),
        "half_spread_pct": 100 * (trades["half_spread"] / trades["premium"]).where(complete).groupby(trades["symbol"]).median(),
    }).round(2)
    print("\n== Long hedged straddle, no costs, % of premium per trade (negative = sellers are paid) ==")
    print(by_symbol.to_string())

    # ── does the straddle pay for realised vol above implied? (a check on the P&L, not on any forecast) ──
    realised_over_implied = np.exp(gaps["oracle"]) - 1.0
    check = {
        "mean_long_return_pct": float(100 * long_return.mean()),
        "median_long_return_pct": float(100 * long_return.median()),
        "mean_realised_over_implied_minus_1_pct": float(100 * realised_over_implied.mean()),
        "mean_log_realised_over_implied": float(gaps["oracle"].mean()),
        "correlation": float(long_return.corr(realised_over_implied)),
        "rank_correlation": float(long_return.corr(realised_over_implied, method="spearman")),
    }
    share_long = {name: float((gaps.loc[complete, name] > 0).mean()) for name in FORECASTS}
    print("\n== Check: long straddle return against realised vol / implied vol - 1, all trades ==")
    for key, value in check.items():
        print(f"  {key:40s} {value:.4f}")
    print("\n== Share of trades where the forecast is above implied vol ==")
    print("  " + "  ".join(f"{name} {share:.2f}" for name, share in share_long.items()))

    # ── does the gap rank the names? ──
    ic = {}
    for name in FORECASTS:
        daily_ic = rank_ic(trades["signal_date"].to_numpy(), gaps[name].to_numpy(), long_return.to_numpy())
        t_stat, p_value = diebold_mariano(daily_ic.to_numpy(), np.zeros(len(daily_ic)), h=HAC_LAGS)
        ic[name] = {"mean_rank_ic": float(daily_ic.mean()), "t_stat": float(t_stat), "p_value": float(p_value), "days": int(len(daily_ic))}
    print("\n== Rank correlation across names, per day, between the gap and the long straddle's return ==")
    print(pd.DataFrame(ic).T.round(4).to_string())

    # ── the books ──
    books, stats, series = run_books(trades, daily, gaps)
    for level in COSTS:
        print(f"\n== Books, costs = {level}: P&L per cohort in % of gross premium ==")
        print(_table(stats, level).to_string())

    # ── is one book better than another? paired block bootstrap on the daily P&L ──
    pairs = [
        ("v6_model/cross_section", "trailing_rv/cross_section"),
        ("v6_model/cross_section", "v6_anchor/cross_section"),
        ("v6_model/cross_section", "har_rv/cross_section"),
        ("v6_model/sign", "short_all"),
        ("v6_anchor/sign", "short_all"),
    ]
    comparisons = {}
    for level in COSTS:
        for a, b in pairs:
            both = pd.concat([series[(a, level)], series[(b, level)]], axis=1).fillna(0.0)
            comparisons[f"{a} vs {b} [{level}]"] = block_bootstrap_sharpe_diff(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy())
    print("\n== Sharpe differences (A - B), 95% interval from a paired block bootstrap ==")
    print(pd.DataFrame(comparisons).T.to_string())

    # ── by year, and in vol points ──
    key_books = ["short_all", "v6_model/sign", "v6_model/cross_section", "trailing_rv/cross_section", "oracle/cross_section"]
    by_year = {}
    for book in key_books:
        cohort = cohort_pnl(trades.assign(hedge_cost=0.0), books[book], spread_fraction=0.0)
        by_year[book] = (100 * cohort.groupby(cohort.index.year).mean()).round(2)
    by_year = pd.DataFrame(by_year)
    print("\n== Mean cohort P&L by year of the forecast, costs = none, % of premium ==")
    print(by_year.to_string())

    _, vega_stats, _ = run_books(trades, daily, gaps, unit="vega")
    print("\n== Same books sized by vega, costs = none and low: mean P&L per cohort in vol points ==")
    print(pd.DataFrame({level: _table(vega_stats, level).loc[key_books, "mean_pct"] / 100.0 for level in ("none", "low")}).round(3).to_string())

    out_dir.mkdir(parents=True, exist_ok=True)
    trades.rename(columns={"hedge_cost": "hedge_cost_per_bp"}).join(gaps[list(FORECASTS)].add_prefix("gap_")) \
        .to_parquet(out_dir / "trades.parquet", index=False)
    pd.DataFrame({f"{book} [{level}]": day for (book, level), day in series.items()}).fillna(0.0).rename_axis("date") \
        .reset_index().to_parquet(out_dir / "daily_pnl.parquet", index=False)
    report = {
        "settings": {"target_days": TARGET_DAYS, "tolerance_days": TOLERANCE_DAYS, "max_strike_gap": MAX_STRIKE_GAP,
                     "hac_lags": HAC_LAGS, "forecasts": FORECASTS,
                     "costs": {k: {"share_of_half_spread": v[0], "hedge_bps": v[1]} for k, v in COSTS.items()}},
        "trades": universe,
        "pnl_check": check,
        "share_forecast_above_implied": share_long,
        "long_straddle_by_symbol": by_symbol.to_dict(orient="index"),
        "rank_ic": ic,
        "books_per_premium": stats,
        "books_per_vega_point": vega_stats,
        "sharpe_differences": comparisons,
        "by_year_no_costs": {book: {int(y): float(v) for y, v in col.items()} for book, col in by_year.items()},
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved: {out_dir}/report.json, trades.parquet, daily_pnl.parquet")


if __name__ == "__main__":
    main()
