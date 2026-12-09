"""
Cheap probe: do three small ideas improve the linear forecast the network is anchored to?

V6 found that the network adds nothing to its anchor (HAR terms + 21-day implied vol,
plus one level shift per fold), and that the level shift helps in a crisis and hurts in
a calm year. This script tests three changes to that anchor with models that fit in
seconds, on the same development test windows as the network.

    1. Range-based volatility     har_iv_rng   HAR + implied vol + trailing vol from each day's
                                               open/high/low/close (data/range_vol.py)
                                  rng_iv       the range terms INSTEAD of the squared-return terms
    2. Change in implied vol      har_iv_div   HAR + implied vol + its change over 5 trading days
                                  har_iv_all   1 and 2 together
    3. Online level correction    <model>+online_<kind>
                                               replace the per-fold constant with a running average
                                               of the forecast's own errors, using only errors that
                                               were already known on the forecast date
                                               (baselines/online_correction.py)

The reference is `har_iv` (no level shift) and `har_iv+static` (the V6-style constant,
refitted here on each training fold).

How the online correction's settings are chosen without looking at the test windows:
the same linear models are also run on 63-day windows BEFORE the first development
fold (back to about two years after the data starts). The kind of correction and its
half-life are picked on those earlier windows only, then applied unchanged to the
development folds. The earlier windows also give the correction a history of errors to
start from.

Every model is refit per fold on rows that end `horizon`+1 trading days before the
test window. Rows with a missing input are left out for every model, so all models are
scored on the same rows.

Usage:
    python scripts/probe_improvements.py --folds-dir runs/liquid_core_v6/outputs \\
        --predictions-dir runs/liquid_core_v6/outputs/predictions
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_surface_factors import build_panel, load_test_windows
from volregime.baselines.har_rv import qlike_level_shift
from volregime.baselines.online_correction import online_level_correction
from volregime.data.range_vol import RANGE_VOL_COLUMNS, range_vol_features
from volregime.data.surface_factors import TRAILING_RV_COLUMNS
from volregime.evaluation.stat_tests import diebold_mariano_panel, per_sample_qlike
from volregime.portfolio.backtest_io import load_ohlcv, load_predictions
from volregime.utils.config import load_config

HAR = TRAILING_RV_COLUMNS
IV_CHANGE_DAYS = 5
IV_CHANGE = f"d_iv{IV_CHANGE_DAYS}"
FEATURE_SETS = {
    "har_iv": HAR + ["log_iv21"],
    "har_iv_rng": HAR + ["log_iv21"] + RANGE_VOL_COLUMNS,
    "rng_iv": RANGE_VOL_COLUMNS + ["abs_r1", "log_iv21"],
    "har_iv_div": HAR + ["log_iv21", IV_CHANGE],
    "har_iv_all": HAR + ["log_iv21"] + RANGE_VOL_COLUMNS + [IV_CHANGE],
}
STATIC_BASES = ["har_iv", "har_iv_all"]          # these also get the V6-style constant shift
KINDS = ["bias", "qlike", "hybrid"]
HALFLIVES = [21, 63, 126, 252, 504, None]        # trading days; None = every matured day counts the same
MIN_TRAIN_DAYS = 504                             # two years before the first earlier window
COVID_DAY = pd.Timestamp("2020-03-16")


# ── inputs ──

def add_range_features(panel: pd.DataFrame, bars: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """Add RANGE_VOL_COLUMNS to [date, symbol] rows, each symbol from its own price bars."""
    parts = [
        range_vol_features(b[["open", "high", "low", "close"]], horizon).rename_axis("date").reset_index().assign(symbol=s)
        for s, b in bars.items()
    ]
    return panel.merge(pd.concat(parts, ignore_index=True), on=["date", "symbol"], how="left")


def add_iv_change(panel: pd.DataFrame, factors: pd.DataFrame, bars: dict[str, pd.DataFrame],
                  days: int = IV_CHANGE_DAYS) -> pd.DataFrame:
    """
    Add d_iv<days>: log implied vol today minus `days` TRADING days ago (the symbol's price calendar).

    Missing when either day has no implied vol; an older value is never used in its place.
    """
    parts = []
    for symbol, rows in factors.groupby("symbol"):
        if symbol not in bars:
            continue
        iv = rows.set_index(pd.to_datetime(rows["date"]))["log_iv21"].reindex(bars[symbol].index)
        parts.append(pd.DataFrame({"date": iv.index, "symbol": symbol, f"d_iv{days}": (iv - iv.shift(days)).to_numpy()}))
    return panel.merge(pd.concat(parts, ignore_index=True), on=["date", "symbol"], how="left")


# ── test windows before the development folds ──

def earlier_windows(dates: np.ndarray, first_start: pd.Timestamp, test_size: int, horizon: int,
                    min_train_days: int) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """
    Back-to-back test windows of `test_size` days that end the day before `first_start`.

    Numbered -1 (the last one), -2, ... and returned oldest first. A window is kept
    only if at least `min_train_days` days lie before its purge gap.
    """
    dates = np.asarray(dates, dtype="datetime64[ns]")
    first = int(np.searchsorted(dates, np.datetime64(first_start)))
    windows, k = [], 1
    while first - k * test_size - (horizon + 1) >= min_train_days:
        start = first - k * test_size
        windows.append((-k, pd.Timestamp(dates[start]), pd.Timestamp(dates[start + test_size - 1])))
        k += 1
    return windows[::-1]


# ── forecasts ──

def walk_forward(panel: pd.DataFrame, windows, horizon: int,
                 feature_sets: dict[str, list[str]] | None = None, static_bases: list[str] | None = None,
                 group_static: dict[str, str] | None = None) -> pd.DataFrame:
    """
    Refit every linear model per fold and return the out-of-sample forecasts of the test windows.

    `feature_sets` (name -> columns) and `static_bases` (models that also get a level-shifted
    copy, "<name>+static") default to this script's; other probes pass their own.
    `group_static` (model -> column) adds "<name>+group_static": one level shift per value of
    that column, each fitted on the training rows with that value.
    """
    feature_sets = FEATURE_SETS if feature_sets is None else feature_sets
    static_bases = STATIC_BASES if static_bases is None else static_bases
    group_static = group_static or {}
    dates = np.unique(panel["date"].to_numpy())
    out = []
    for fold, test_start, test_end in windows:
        first_test = int(np.searchsorted(dates, np.datetime64(test_start)))
        cutoff = dates[max(first_test - (horizon + 1), 0)]   # last training day: its target ends before the test window
        train = panel[panel["date"] <= cutoff]
        test = panel[(panel["date"] >= test_start) & (panel["date"] <= test_end)].copy()
        if len(train) < 500 or test.empty:
            continue
        test["fold"] = fold
        for name, feats in feature_sets.items():
            model = LinearRegression().fit(train[feats], train["target_rv"])
            test[name] = model.predict(test[feats])
            if name in static_bases:
                test[f"{name}+static"] = test[name] + qlike_level_shift(model.predict(train[feats]),
                                                                        train["target_rv"].to_numpy())
            if name in group_static:
                fitted, truth, group = model.predict(train[feats]), train["target_rv"].to_numpy(), train[group_static[name]].to_numpy()
                shifts = {value: qlike_level_shift(fitted[group == value], truth[group == value]) for value in np.unique(group)}
                test[f"{name}+group_static"] = test[name] + test[group_static[name]].map(shifts).to_numpy()
        out.append(test)
    return pd.concat(out, ignore_index=True)


def correction(preds: pd.DataFrame, base: str, kind: str, halflife: float | None, horizon: int,
               calendar: np.ndarray | None = None) -> np.ndarray:
    """
    The online level correction for the forecasts in column `base`.

    "hybrid" tracks the mean log error quickly and the convexity term slowly:
    bias(halflife) + [qlike(no half-life) - bias(no half-life)]. The mean error can be
    read off a short window; the gap between it and the QLIKE-optimal shift comes from
    rare spikes and needs a long one.
    """
    def run(k, h):
        return online_level_correction(preds["date"].to_numpy(), preds[base].to_numpy(), preds["target_rv"].to_numpy(),
                                       horizon=horizon, halflife=h, kind=k, calendar=calendar)
    if kind != "hybrid":
        return run(kind, halflife)
    return run("bias", halflife) + run("qlike", None) - run("bias", None)


def _fold_mean_qlike(pred: np.ndarray, target: np.ndarray, fold: np.ndarray) -> float:
    return float(pd.Series(per_sample_qlike(pred, target)).groupby(fold).mean().mean())


def candidate_forecasts(preds: pd.DataFrame, base: str, horizon: int, calendar: np.ndarray | None = None) -> pd.DataFrame:
    """One row per (kind, half-life): kind, halflife and `corrected`, the corrected forecast of every row of `preds`."""
    return pd.DataFrame([
        {"kind": kind, "halflife": halflife,
         "corrected": preds[base].to_numpy() + correction(preds, base, kind, halflife, horizon, calendar)}
        for kind in KINDS for halflife in HALFLIVES
    ])


def select_correction(preds: pd.DataFrame, base: str, horizon: int,
                      calendar: np.ndarray | None = None) -> tuple[tuple[str, int | None], pd.DataFrame]:
    """
    Pick the kind and half-life with the lowest fold-mean QLIKE on the folds numbered below zero.

    A correction on a day uses only errors from earlier days, so the development
    folds (numbered from zero) play no part in the choice.

    Returns ((kind, halflife), scores) where scores has one row per candidate: kind, halflife, qlike.
    """
    candidates = candidate_forecasts(preds, base, horizon, calendar)
    target, fold = preds["target_rv"].to_numpy(), preds["fold"].to_numpy()
    earlier = fold < 0
    candidates["qlike"] = [_fold_mean_qlike(c[earlier], target[earlier], fold[earlier]) for c in candidates["corrected"]]
    scores = candidates.drop(columns="corrected")
    scores["halflife"] = scores["halflife"].astype("float64")
    best = scores.loc[scores["qlike"].idxmin()]
    return (str(best["kind"]), _halflife(best["halflife"])), scores


def _halflife(value) -> int | None:
    return None if pd.isna(value) else int(value)


# ── why a level correction does or does not work ──

def error_autocorrelation(preds: pd.DataFrame, base: str, lags: list[int]) -> dict[int, float]:
    """
    Autocorrelation of the daily mean log error (target - forecast, averaged over the day's rows).

    An error becomes known `horizon` days after the forecast. If the series is
    uncorrelated at that lag, a known error says nothing about today's.
    """
    daily = (preds["target_rv"] - preds[base]).groupby(preds["date"].to_numpy()).mean().sort_index()
    return {int(lag): float(daily.autocorr(lag)) for lag in lags}


def with_oracle_fold_shift(preds: pd.DataFrame, base: str) -> np.ndarray:
    """
    `base` plus the best constant of each test fold, fitted on that fold's OWN targets.

    Not a forecast: it uses the answers. It is the most any once-per-fold level
    correction could reach, so it bounds what there is to gain.
    """
    out = preds[base].to_numpy().copy()
    for _, idx in preds.groupby("fold").indices.items():
        out[idx] += qlike_level_shift(out[idx], preds["target_rv"].to_numpy()[idx])
    return out


# ── scoring ──

def score_table(preds: pd.DataFrame, models: list[str], reference: str,
                exclude_fold: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One row per model: fold-mean QLIKE and log-MSE, mean log error, folds better than the
    reference and the panel Diebold-Mariano test against it (negative = better).

    Returns (table, per-fold QLIKE).
    """
    target = preds["target_rv"].to_numpy()
    fold = preds["fold"].to_numpy()
    losses = {m: per_sample_qlike(preds[m].to_numpy(), target) for m in models}
    per_fold = pd.DataFrame(losses).groupby(fold).mean()
    rows = {}
    for m in models:
        error = preds[m].to_numpy() - target
        row = {"qlike": per_fold[m].mean()}
        if exclude_fold is not None:
            row["qlike_ex_covid"] = per_fold[m].drop(index=exclude_fold, errors="ignore").mean()
        row["log_mse"] = pd.Series(error ** 2).groupby(fold).mean().mean()
        row["mean_log_err"] = error.mean()
        if m != reference:
            row["folds_better"] = f"{int((per_fold[m] < per_fold[reference]).sum())}/{len(per_fold)}"
            row["dm_stat"], row["dm_p"] = diebold_mariano_panel(losses[m], losses[reference], preds["date"].values)
        rows[m] = row
    return pd.DataFrame(rows).T, per_fold


def _show(title: str, table: pd.DataFrame) -> None:
    print(f"\n== {title} ==")
    print(table.to_string(float_format=lambda v: f"{v:.4f}", na_rep=""))


def _records(table: pd.DataFrame) -> dict:
    return json.loads(table.to_json(orient="index"))


def main():
    parser = argparse.ArgumentParser(description="Probe: range-based vol, implied-vol change, online level correction")
    parser.add_argument("--folds-dir", required=True, help="Folder with fold_*_summary.json (the development test windows)")
    parser.add_argument("--predictions-dir", default=None,
                        help="Optional: the pipeline's predictions, compared on the rows they share")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config()
    horizon = int(config["data"]["targets"]["forward_horizon"])
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "runs" / "probe_improvements"

    print("Loading the samples ...")
    panel = build_panel(config)
    bars = load_ohlcv(config["paths"]["raw_dir"], sorted(panel["symbol"].unique()))
    factors = pd.read_parquet(Path(config["paths"]["canonical_dir"]) / "surface_factors.parquet")
    panel = add_iv_change(add_range_features(panel, bars, horizon), factors, bars)

    needed = sorted({c for feats in FEATURE_SETS.values() for c in feats}) + ["target_rv"]
    missing = panel[needed].isna().sum()
    n_all = len(panel)
    panel = panel.dropna(subset=needed).reset_index(drop=True)
    print(f"Panel: {len(panel):,} complete rows of {n_all:,} ({panel['symbol'].nunique()} symbols, "
          f"{panel['date'].min().date()} -> {panel['date'].max().date()})")
    print("Rows missing each input:", {k: int(v) for k, v in missing.items() if v})

    development = load_test_windows(Path(args.folds_dir))
    dates = np.unique(panel["date"].to_numpy())
    first_start, first_end = development[0][1], development[0][2]
    test_size = int(((dates >= np.datetime64(first_start)) & (dates <= np.datetime64(first_end))).sum())
    earlier = earlier_windows(dates, first_start, test_size, horizon, MIN_TRAIN_DAYS)
    print(f"Windows: {len(earlier)} earlier ({earlier[0][1].date()} -> {earlier[-1][2].date()}), "
          f"{len(development)} development ({first_start.date()} -> {development[-1][2].date()})")

    preds = walk_forward(panel, earlier + development, horizon)
    calendar = np.union1d(bars["SPY"].index.to_numpy().astype("datetime64[ns]"),
                          preds["date"].to_numpy().astype("datetime64[ns]"))

    # ── settings of the online correction: chosen on the earlier windows only ──
    chosen, earlier_scores = select_correction(preds, "har_iv", horizon, calendar)
    best_per_kind = {
        kind: _halflife(rows.loc[rows["qlike"].idxmin(), "halflife"])
        for kind, rows in earlier_scores.groupby("kind")
    }
    for kind, halflife in best_per_kind.items():
        preds[f"har_iv+online_{kind}"] = preds["har_iv"] + correction(preds, "har_iv", kind, halflife, horizon, calendar)
    preds["har_iv_all+online"] = preds["har_iv_all"] + correction(preds, "har_iv_all", *chosen, horizon, calendar)
    print(f"\nOnline correction chosen on the earlier windows: kind={chosen[0]}, half-life={chosen[1]} days")
    print("Best half-life per kind (earlier windows):", best_per_kind)

    is_dev = preds["fold"] >= 0
    dev, before = preds[is_dev].reset_index(drop=True), preds[~is_dev].reset_index(drop=True)
    covid_fold = next((f for f, start, end in development if start <= COVID_DAY <= end), None)
    feature_models = list(FEATURE_SETS)
    level_models = ["har_iv", "har_iv+static"] + [f"har_iv+online_{k}" for k in KINDS] + ["har_iv_all+static", "har_iv_all+online"]

    features_dev, per_fold = score_table(dev, feature_models + level_models[1:], "har_iv", covid_fold)
    levels_dev, _ = score_table(dev, level_models, "har_iv+static", covid_fold)
    features_before, _ = score_table(before, feature_models + level_models[1:], "har_iv")
    _show(f"Development folds: {len(dev):,} rows, {dev['fold'].nunique()} folds. Reference: har_iv", features_dev)
    _show("Development folds, level corrections. Reference: har_iv+static (the V6-style constant)", levels_dev)
    _show(f"Earlier windows (settings were chosen here): {len(before):,} rows, {before['fold'].nunique()} windows", features_before)

    # every candidate on the development folds: shown for robustness, NOT used to choose
    candidates = candidate_forecasts(preds, "har_iv", horizon, calendar)
    target, fold = preds["target_rv"].to_numpy(), preds["fold"].to_numpy()
    dev_mask = fold >= 0
    sensitivity = earlier_scores.rename(columns={"qlike": "qlike_earlier"}).assign(
        qlike_development=[_fold_mean_qlike(c[dev_mask], target[dev_mask], fold[dev_mask]) for c in candidates["corrected"]])
    _show("Every candidate (the development column was not used to choose)", sensitivity)

    # why: how long an error lasts, and how much a perfectly informed level correction would give
    lags = [1, 5, horizon, 2 * horizon, 3 * horizon]
    persistence = error_autocorrelation(preds, "har_iv", lags)
    dev = dev.assign(**{"har_iv+oracle": with_oracle_fold_shift(dev, "har_iv")})
    oracle_dev, _ = score_table(dev, ["har_iv", "har_iv+static", "har_iv+oracle"], "har_iv+static", covid_fold)
    fold_shift = (dev["har_iv+oracle"] - dev["har_iv"]).groupby(dev["fold"]).first()
    print(f"\nDaily mean log error of har_iv, autocorrelation by lag (errors are known after {horizon} days):",
          {k: round(v, 3) for k, v in persistence.items()})
    _show("Upper bound: har_iv+oracle uses each test fold's own best constant (not a forecast)", oracle_dev)
    print(f"Best constant per development fold: median {fold_shift.median():.3f}, min {fold_shift.min():.3f}, "
          f"max {fold_shift.max():.3f}; correlation with the previous fold's {fold_shift.autocorr(1):.3f}")

    report = {
        "horizon": horizon,
        "rows": {"panel_complete": int(len(panel)), "panel_all": int(n_all), "development": int(len(dev)), "earlier": int(len(before))},
        "rows_missing_each_input": {k: int(v) for k, v in missing.items() if v},
        "windows": {"earlier": len(earlier), "earlier_first": str(earlier[0][1].date()), "development": len(development)},
        "online_correction": {"chosen_kind": chosen[0], "chosen_halflife": chosen[1], "best_halflife_per_kind": best_per_kind,
                              "candidates": json.loads(sensitivity.to_json(orient="records"))},
        "covid_fold": covid_fold,
        "note": "qlike and log_mse: lower is better. mean_log_err = forecast - target in logs (positive = forecast too high). "
                "dm_stat is against the table's reference; negative = better.",
        "diagnostics": {
            "error_autocorrelation_by_lag": persistence,
            "oracle_note": "har_iv+oracle adds each test fold's own best constant: an upper bound, not a forecast",
            "development_oracle_vs_static": _records(oracle_dev),
            "best_constant_per_development_fold": {int(k): float(v) for k, v in fold_shift.items()},
            "best_constant_autocorrelation_across_folds": float(fold_shift.autocorr(1)),
        },
        "development_vs_har_iv": _records(features_dev),
        "development_levels_vs_static": _records(levels_dev),
        "earlier_vs_har_iv": _records(features_before),
    }

    if args.predictions_dir:
        pipeline = load_predictions(args.predictions_dir, with_baselines=True)
        keep = {"rv_pred": "v6_model", "har_iv_adj": "v6_anchor", "har_iv": "v6_har_iv"}
        shared = dev.merge(pipeline[["date", "symbol"] + list(keep)].rename(columns=keep), on=["date", "symbol"], how="inner")
        shared_models = list(keep.values()) + ["har_iv", "har_iv+static", f"har_iv+online_{chosen[0]}", "har_iv_all", "har_iv_all+online"]
        vs_anchor, _ = score_table(shared, shared_models, "v6_anchor", covid_fold)
        _show(f"Rows shared with the V6 run: {len(shared):,} of its {len(pipeline):,}. Reference: v6_anchor", vs_anchor)
        report["shared_with_v6_vs_anchor"] = {"n": int(len(shared)), "n_v6": int(len(pipeline)), **_records(vs_anchor)}

    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_dir / "predictions.parquet", index=False)
    per_fold.to_csv(out_dir / "per_fold_qlike.csv", index_label="fold")
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
