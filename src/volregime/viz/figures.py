"""
The V6 figure set: one function per figure, each returning a matplotlib Figure.

The functions take plain tables and arrays (what the run saved), so they can be tested
without a run. scripts/make_figures.py reads a run and writes every figure to figs/v6/.

Colour is assigned by the job it does:
    one series, or ranked bars        SERIES[0]
    the series that is the point      SERIES[0], the comparison in MUTED
    several named series              SERIES in a fixed order per name (ANCHOR_SLOTS)
    better / worse than a reference   BETTER / WORSE
    magnitude on a grid               one hue, light to dark (SEQUENTIAL, SEQUENTIAL_2)
Text is always in the ink colours, never in a series colour.
"""

from __future__ import annotations

import functools
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..evaluation.forecast_metrics import qlike

# ── palette (light surface) ──
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MUTED = "#9c9c9c"
BETTER, WORSE = "#257de0", "#ec4647"
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"])
SEQUENTIAL_2 = LinearSegmentedColormap.from_list("orange", ["#fde6d8", "#f9b48e", "#f47230", "#b94d17", "#7a300b"])

# every anchor feature keeps its colour in every figure, whatever the column order
ANCHOR_SLOTS = {name: SERIES[i] for i, name in enumerate(
    ["log_iv21", "log_rv5", "log_rv21", "log_rv63", "abs_r1", "term_slope", "skew", "fly"])}

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42,
}


def _styled(function):
    """Run a figure function under the house style (RC applies to everything it draws)."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(RC):
            return function(*args, **kwargs)
    return wrapper


def _figure(title: str, nrows: int = 1, ncols: int = 1, figsize=(7.2, 4.0), **kwargs):
    """A figure with its title top left; every panel then states its own point in a left title."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained", **kwargs)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    return fig, axes


def _note(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=9, color=INK_2)


def _marker(color: str) -> dict:
    """A dot of at least 8px with a ring in the surface colour."""
    return {"marker": "o", "markersize": 6.5, "markerfacecolor": color, "markeredgecolor": "white", "markeredgewidth": 1.5}


def _end_label(ax, x, y, text: str) -> None:
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5,
                color=INK, annotation_clip=False)


def _date_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="x", visible=False)


@_styled
def save(fig: Figure, out_dir: str | Path, name: str) -> list[Path]:
    """Write <name>.pdf and <name>.png into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=200)
    return paths


# ── forecast accuracy ──

def per_fold_table(preds: pd.DataFrame) -> pd.DataFrame:
    """
    One row per fold from the saved predictions (with the baseline columns merged in).

    Columns: fold, test_start, n, qlike_model, qlike_har_rv, qlike_anchor, qlike_har_rv_adj (when
    the run saved the level-adjusted HAR), mean_abs_correction (|forecast - anchor|) and
    expert_spread (sd between the six experts).
    """
    experts = [c for c in preds.columns if c.startswith("expert_")]
    rows = []
    for fold, g in preds.groupby("fold"):
        rows.append({
            "fold": int(fold), "test_start": g["date"].min(), "n": len(g),
            "qlike_model": qlike(g["rv_pred"], g["target_rv"]),
            "qlike_har_rv": qlike(g["har_rv"], g["target_rv"]),
            "qlike_anchor": qlike(g["rv_anchor"], g["target_rv"]),
            **({"qlike_har_rv_adj": qlike(g["har_rv_adj"], g["target_rv"])} if "har_rv_adj" in g else {}),
            "mean_abs_correction": float((g["rv_pred"] - g["rv_anchor"]).abs().mean()),
            "expert_spread": float(g[experts].std(axis=1, ddof=0).mean()) if experts else float("nan"),
        })
    table = pd.DataFrame(rows)
    return table.set_index(table["fold"].rename(None))


@_styled
def fold_stability(table: pd.DataFrame) -> Figure:
    """
    QLIKE of the model minus a reference, fold by fold.

    References: HAR-RV as usually fitted (on logs); HAR-RV raised to the QLIKE level, when the
    run saved it, which is the like-for-like comparison (a forecast fitted on logs sits low in
    variance terms, and about half of the gap to plain HAR-RV is that level alone); and the
    model's own anchor, which isolates what the network adds.
    """
    references = [("qlike_har_rv", "HAR-RV fitted on logs")]
    if "qlike_har_rv_adj" in table:
        references.append(("qlike_har_rv_adj", "level-adjusted HAR-RV (like for like)"))
    references.append(("qlike_anchor", "its own anchor (HAR + implied vol)"))
    fig, axes = _figure("Forecast loss by walk-forward fold", nrows=len(references),
                        figsize=(7.6, 2.7 * len(references)), sharex=True)
    x = np.arange(len(table))
    starts = pd.to_datetime(table["test_start"])
    for ax, (column, name) in zip(axes, references):
        diff = (table["qlike_model"] - table[column]).to_numpy()
        ax.bar(x, diff, width=0.62, color=[BETTER if d < 0 else WORSE for d in diff], linewidth=0)
        ax.axhline(0, color=AXIS, linewidth=0.8, label="_ref:zero")
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("QLIKE, model minus reference")
        _note(ax, f"Model vs {name}: lower loss in {int((diff < 0).sum())} of {len(diff)} folds")
        extreme = int(np.argmax(np.abs(diff)))
        decimals = 2 if abs(diff[extreme]) >= 0.1 else 3
        ax.annotate(f"{diff[extreme]:.{decimals}f}", (x[extreme], diff[extreme]), xytext=(8, 0), textcoords="offset points",
                    va="top" if diff[extreme] < 0 else "bottom", fontsize=8.5, color=INK)
    axes[0].legend(handles=[Patch(color=BETTER, label="model better"), Patch(color=WORSE, label="model worse")],
                   loc="lower right", ncols=2)
    first_of_year = [i for i in range(len(starts)) if i == 0 or starts.iloc[i].year != starts.iloc[i - 1].year]
    axes[-1].set_xticks(first_of_year, [str(starts.iloc[i].year) for i in first_of_year])
    axes[-1].set_xlabel("Start of the fold's test window")
    return fig


def _vol_ticks(ax, lo: float, hi: float) -> None:
    """Label a log-volatility axis in volatility (over the 21-day horizon, not annualised)."""
    levels = [v for v in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6) if lo <= np.log(v) <= hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.log(levels), [f"{v:.0%}" for v in levels])


def _log_rms(log_vol: np.ndarray) -> float:
    """Log of the root-mean-square volatility of values given in logs."""
    return float(0.5 * np.log(np.mean(np.exp(2.0 * log_vol))))


@_styled
def forecast_calibration(forecasts: dict[str, np.ndarray], realised: np.ndarray, n_bins: int = 20) -> Figure:
    """
    Realised against forecast volatility in equal-count bins of the forecast.

    Both axes are the root-mean-square volatility of a bin, in logs: x of the forecast, y of
    what was realised. QLIKE is minimised by the expected realised VARIANCE, so a forecast
    trained on it is calibrated when the dots lie on the diagonal. (The mean of log realised
    vol sits below that by construction and is the wrong yardstick.) The first forecast is
    the one the figure is about; the others are drawn in grey.
    """
    fig, ax = _figure("Forecast calibration", figsize=(5.6, 5.0))
    realised = np.asarray(realised, dtype=float)
    lo, hi = np.inf, -np.inf
    handles = []
    for i, (name, forecast) in enumerate(forecasts.items()):
        forecast = np.asarray(forecast, dtype=float)
        bins = np.array_split(np.argsort(forecast, kind="stable"), n_bins)
        x = np.array([_log_rms(forecast[b]) for b in bins])
        y = np.array([_log_rms(realised[b]) for b in bins])
        color = SERIES[0] if i == 0 else MUTED
        handles += ax.plot(x, y, color=color, label=name, zorder=3 - i, **_marker(color))
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    pad = 0.05 * (hi - lo)
    diagonal, = ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, linewidth=1.0, label="ref:perfect", zorder=1)
    ax.legend(handles=handles + [Line2D([], [], color=AXIS, linewidth=1.0)],
              labels=list(forecasts) + ["forecast = realised"], loc="upper left")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    _vol_ticks(ax, lo - pad, hi + pad)
    ax.set_xlabel("Forecast 21-day volatility (root mean square of the bin, log scale)")
    ax.set_ylabel("Realised volatility (root mean square of the bin)")
    _note(ax, f"Each dot is one of {n_bins} equal-count bins of the forecast; on the line = calibrated")
    return fig


# ── the anchor, the gate and the correction ──

@_styled
def anchor_weights(anchor_by_fold: pd.DataFrame) -> Figure:
    """The anchor's weights (full tier) across folds, one line per feature it uses."""
    fig, ax = _figure("Weights of the anchor forecast across folds", figsize=(7.6, 4.2))
    x = pd.to_datetime(anchor_by_fold["test_start"])
    for name, color in ANCHOR_SLOTS.items():
        if name in anchor_by_fold and anchor_by_fold[name].notna().any():
            ax.plot(x, anchor_by_fold[name], color=color, label=name)
    ax.axhline(0, color=AXIS, linewidth=0.8, label="_ref:zero")
    if "log_iv21" in anchor_by_fold and anchor_by_fold["log_iv21"].notna().any():
        _end_label(ax, x.iloc[-1], anchor_by_fold["log_iv21"].iloc[-1], "implied vol")
    ax.legend(loc="center left", bbox_to_anchor=(1.09, 0.5))
    _date_axis(ax)
    ax.set_xlabel("Start of the fold's test window")
    ax.set_ylabel("OLS weight on the feature")
    _note(ax, "Refitted on each fold's training window; log_iv21 is the 21-day implied vol")
    return fig


def _cell_gaps(ax, n_rows: int, n_cols: int) -> None:
    """A thin gap in the surface colour between the cells of a small table."""
    ax.grid(visible=False)
    ax.hlines(np.arange(1, n_rows) - 0.5, -0.5, n_cols - 0.5, color="white", linewidth=2.0)
    ax.vlines(np.arange(1, n_cols) - 0.5, -0.5, n_rows - 0.5, color="white", linewidth=2.0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _annotate_cells(ax, values: np.ndarray, image, fmt: str) -> None:
    lo, hi = image.get_clim()
    for (i, j), value in np.ndenumerate(values):
        dark = (value - lo) / (hi - lo + 1e-12) > 0.5
        ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=8, color="white" if dark else INK)


@_styled
def gate_heatmap(gate: pd.DataFrame, note: str = "Rows sum to 1") -> Figure:
    """Expert weights by regime (rows: the known regime; columns: the experts)."""
    fig, ax = _figure("Which expert each regime is routed to", figsize=(6.4, 4.8))
    values = gate.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0.0, vmax=1.0, aspect="auto")
    _annotate_cells(ax, values, image, ".2f")
    ax.set_yticks(range(len(gate.index)), [str(r).replace("_", " ") for r in gate.index])
    ax.set_xticks(range(len(gate.columns)), [str(c).removeprefix("expert_").replace("_", " ") for c in gate.columns],
                  rotation=30, ha="right")
    ax.set_xlabel("Expert (named after the regime it starts as the specialist of)")
    ax.set_ylabel("Regime on the sample date")
    _cell_gaps(ax, *values.shape)
    _note(ax, note)
    return fig


@_styled
def correction_size(table: pd.DataFrame, anchor_sd: float) -> Figure:
    """How much the network adds to the anchor, and how far the experts disagree, fold by fold."""
    fig, ax = _figure("Size of the network's correction by fold", figsize=(7.6, 4.0))
    x = pd.to_datetime(table["test_start"])
    for column, label, color in (("mean_abs_correction", "mean |correction|", SERIES[0]),
                                 ("expert_spread", "spread between the experts", SERIES[1])):
        ax.plot(x, table[column], color=color, label=label)
        _end_label(ax, x.iloc[-1], table[column].iloc[-1], f"{table[column].iloc[-1]:.3f}")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    _date_axis(ax)
    ax.set_xlabel("Start of the fold's test window")
    ax.set_ylabel("log volatility")
    _note(ax, f"For scale: the anchor forecast varies with an sd of {anchor_sd:.2f} across the same rows")
    return fig


# ── the surface ──

def _moneyness_ticks(ax, n_columns: int, moneyness: tuple[float, float], levels) -> None:
    """Ticks at K/S levels on a grid whose columns are evenly spaced in log-moneyness."""
    lo, hi = np.log(moneyness[0]), np.log(moneyness[1])
    ax.set_xticks([(np.log(k) - lo) / (hi - lo) * n_columns - 0.5 for k in levels], [f"{k:.2f}" for k in levels])


@_styled
def surface_attribution(heatmap: np.ndarray, maturity_days: list[int], moneyness: tuple[float, float]) -> Figure:
    """Where on the surface the correction is sensitive: gradient x input, scaled to the largest cell."""
    fig, ax = _figure("Surface cells the network's correction responds to", figsize=(7.2, 4.4))
    image = ax.imshow(heatmap, cmap=SEQUENTIAL, vmin=0.0, vmax=float(np.max(heatmap)) or 1.0, aspect="auto", origin="lower")
    ax.set_yticks(range(len(maturity_days)), [str(d) for d in maturity_days])
    _moneyness_ticks(ax, heatmap.shape[1], moneyness, np.linspace(moneyness[0], moneyness[1], 5))
    ax.set_xlabel("Moneyness K/S (puts left of 1, calls right)")
    ax.set_ylabel("Maturity bucket (days)")
    ax.grid(visible=False)
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label("|gradient x input|, largest cell = 1")
    bar.outline.set_visible(False)
    _note(ax, "Mean over test rows; the six channels combined")
    return fig


@_styled
def patch_importance(gradient: np.ndarray, rollout: np.ndarray, maturity_days: list[int],
                     moneyness: tuple[float, float]) -> Figure:
    """The same question per ViT patch, by two methods: gradient x input and attention rollout."""
    fig, axes = _figure("Importance of the surface patches, two methods", ncols=2, figsize=(9.2, 3.9), sharey=True)
    n_rows, n_cols = gradient.shape
    per_patch = len(maturity_days) // n_rows
    row_names = [f"{maturity_days[i * per_patch]}–{maturity_days[(i + 1) * per_patch - 1]}" for i in range(n_rows)]
    edges = np.exp(np.linspace(np.log(moneyness[0]), np.log(moneyness[1]), n_cols + 1))
    panels = ((axes[0], gradient, SEQUENTIAL, ".2f", "Gradient x input of the correction (largest patch = 1)"),
              (axes[1], rollout, SEQUENTIAL_2, ".1%", "Share of rolled-out attention (sums to 100%)"))
    for ax, values, cmap, fmt, text in panels:
        image = ax.imshow(values, cmap=cmap, vmin=0.0, vmax=float(np.max(values)) or 1.0, aspect="auto", origin="lower")
        _annotate_cells(ax, values, image, fmt)
        ax.set_xticks(np.arange(n_cols + 1) - 0.5, [f"{e:.2f}" for e in edges])
        ax.set_xlabel("Moneyness K/S")
        _cell_gaps(ax, n_rows, n_cols)
        _note(ax, text)
    axes[0].set_yticks(range(n_rows), row_names)
    axes[0].set_ylabel("Maturity (days)")
    return fig


# ── which inputs the correction uses ──

def _ranked_bars(ax, names: list[str], values: list[float], label_values: bool) -> None:
    order = np.argsort(values, kind="stable")[::-1]
    names, values = [names[i] for i in order], [values[i] for i in order]
    ax.barh(range(len(values)), values, height=0.62, color=SERIES[0], linewidth=0)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.15 if values and max(values) > 0 else 1)
    if label_values:
        for i, value in enumerate(values):
            ax.annotate(f"{value:.4f}", (value, i), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)


@_styled
def context_importance(grouped: dict[str, float], top: int | None = None) -> Figure:
    """Mean |SHAP| of the correction per context feature, the regime counted as one feature."""
    items = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)[:top]
    fig, ax = _figure("Context features behind the network's correction", figsize=(6.8, 0.27 * len(items) + 1.6))
    _ranked_bars(ax, [name for name, _ in items], [value for _, value in items], label_values=False)
    ax.set_xlabel("Mean |SHAP value| (log volatility)")
    _note(ax, "Surface and returns held at their training average; 'regime' sums its six columns")
    return fig


@_styled
def input_block_effect(effects: pd.DataFrame, correction_mean_abs: float) -> Figure:
    """Mean change in the correction when one input is replaced by its training average."""
    fig, ax = _figure("How much each input moves the correction", figsize=(6.8, 3.2))
    _ranked_bars(ax, [str(b).replace("_", " ") for b in effects["block"]], effects["mean_abs_change"].tolist(),
                 label_values=True)
    ax.set_xlabel("Mean |change in the correction| (log volatility)")
    _note(ax, f"One input at a time set to its training average; mean |correction| is {correction_mean_abs:.3f}")
    return fig


# ── the overlay backtest ──

LABELS = ("Overlay", "Equal-weight basket")


def _curves(equity: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    dates = pd.to_datetime(equity["date"])
    return dates, equity["equity"].astype(float), (1.0 + equity["underlying_ret"].astype(float)).cumprod()


@_styled
def equity_curve(equity: pd.DataFrame) -> Figure:
    """Growth of 1 for the overlay and for holding the basket, with the drawdown of each below."""
    fig, axes = _figure("Volatility-targeting overlay against holding the basket", nrows=2, figsize=(7.6, 5.6),
                        sharex=True, height_ratios=[2, 1])
    dates, overlay, basket = _curves(equity)
    for series, label, color in ((overlay, LABELS[0], SERIES[0]), (basket, LABELS[1], MUTED)):
        axes[0].plot(dates, series, color=color, label=label, linewidth=1.4)
        _end_label(axes[0], dates.iloc[-1], series.iloc[-1], f"{series.iloc[-1]:.2f}")
        drawdown = series / series.cummax() - 1.0
        axes[1].plot(dates, drawdown, color=color, label=label, linewidth=1.2)
    axes[0].legend(loc="upper left")
    axes[0].set_ylabel("Growth of 1")
    _note(axes[0], f"{dates.iloc[0]:%b %Y} to {dates.iloc[-1]:%b %Y}, costs included")
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[1].set_ylabel("Drawdown")
    _note(axes[1], f"Deepest drawdown: overlay {(overlay / overlay.cummax() - 1).min():.0%}, "
                   f"basket {(basket / basket.cummax() - 1).min():.0%}")
    _date_axis(axes[1])
    axes[0].grid(axis="x", visible=False)
    return fig


@_styled
def rolling_performance(equity: pd.DataFrame, window: int = 252) -> Figure:
    """Rolling Sharpe ratio of the overlay and of the basket."""
    fig, ax = _figure(f"Rolling {window}-day Sharpe ratio", figsize=(7.6, 3.8))
    dates = pd.to_datetime(equity["date"])
    for column, label, color in (("strategy_ret", LABELS[0], SERIES[0]), ("underlying_ret", LABELS[1], MUTED)):
        returns = equity[column].astype(float)
        sharpe = returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(252)
        ax.plot(dates, sharpe, color=color, label=label, linewidth=1.4)
    ax.axhline(0, color=AXIS, linewidth=0.8, label="_ref:zero")
    ax.legend(loc="lower left", ncols=2)
    _date_axis(ax)
    ax.set_ylabel("Sharpe ratio (annualised)")
    _note(ax, "Mean over sd of daily returns in the trailing window, times the square root of 252")
    return fig
