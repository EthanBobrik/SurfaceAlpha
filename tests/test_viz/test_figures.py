"""Tests for viz/figures.py — the V6 figure set. Each figure is checked for the marks that carry its data."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from volregime.viz import figures as F

REGIMES = ["bull_quiet", "bull_volatile", "bear_quiet", "bear_volatile", "sideways_quiet", "sideways_volatile"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _bars(ax):
    return [p for p in ax.patches if p.get_width() > 0 or p.get_height() != 0]


def _lines(ax):
    """Data lines of an axis (reference lines are drawn with a 'ref:' label)."""
    return [line for line in ax.get_lines() if not str(line.get_label()).startswith(("ref:", "_"))]


def _predictions(n_folds=4, per_fold=60, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for fold in range(n_folds):
        dates = pd.bdate_range("2020-01-01", periods=per_fold) + pd.DateOffset(months=3 * fold)
        target = rng.normal(-1.9, 0.4, per_fold)
        anchor = target + rng.normal(0, 0.15, per_fold)
        frame = pd.DataFrame({"fold": fold, "date": dates, "symbol": "AAA", "target_rv": target,
                              "rv_anchor": anchor, "rv_pred": anchor + rng.normal(0.01, 0.02, per_fold),
                              "har_rv": target + rng.normal(0, 0.3, per_fold)})
        for k in range(6):
            frame[f"expert_{k}"] = frame["rv_pred"] + rng.normal(0, 0.01 * (fold + 1), per_fold)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class TestPerFoldTable:
    def test_one_row_per_fold_with_its_first_test_date(self):
        preds = _predictions()
        table = F.per_fold_table(preds)
        assert table["fold"].tolist() == [0, 1, 2, 3]
        assert table["test_start"].tolist() == preds.groupby("fold")["date"].min().tolist()

    def test_qlike_is_the_evaluation_metric_per_fold(self):
        from volregime.evaluation.forecast_metrics import qlike
        preds = _predictions()
        table = F.per_fold_table(preds)
        fold2 = preds[preds["fold"] == 2]
        assert table.loc[2, "qlike_model"] == pytest.approx(qlike(fold2["rv_pred"], fold2["target_rv"]))
        assert table.loc[2, "qlike_har_rv"] == pytest.approx(qlike(fold2["har_rv"], fold2["target_rv"]))
        assert table.loc[2, "qlike_anchor"] == pytest.approx(qlike(fold2["rv_anchor"], fold2["target_rv"]))

    def test_the_level_adjusted_har_is_scored_when_the_run_saved_it(self):
        from volregime.evaluation.forecast_metrics import qlike
        preds = _predictions()
        assert "qlike_har_rv_adj" not in F.per_fold_table(preds)
        preds["har_rv_adj"] = preds["har_rv"] + 0.1
        fold3 = preds[preds["fold"] == 3]
        assert F.per_fold_table(preds).loc[3, "qlike_har_rv_adj"] == pytest.approx(qlike(fold3["har_rv_adj"], fold3["target_rv"]))

    def test_correction_and_expert_spread(self):
        preds = _predictions()
        table = F.per_fold_table(preds)
        fold1 = preds[preds["fold"] == 1]
        assert table.loc[1, "mean_abs_correction"] == pytest.approx((fold1["rv_pred"] - fold1["rv_anchor"]).abs().mean())
        spread = fold1[[f"expert_{k}" for k in range(6)]].std(axis=1, ddof=0).mean()
        assert table.loc[1, "expert_spread"] == pytest.approx(spread)
        assert table["expert_spread"].is_monotonic_increasing            # the fixture widens the experts fold by fold


class TestFoldStability:
    def _table(self):
        return pd.DataFrame({"fold": range(5), "test_start": pd.date_range("2020-01-01", periods=5, freq="QS"),
                             "qlike_model": [-4.0, -3.9, -3.5, -4.2, -4.1], "qlike_har_rv": [-3.9, -3.8, -3.6, -4.0, -4.0],
                             "qlike_anchor": [-4.0, -3.89, -3.5, -4.21, -4.1]})

    def test_two_panels_with_one_bar_per_fold(self):
        fig = F.fold_stability(self._table())
        assert len(fig.axes) == 2 and all(len(_bars(ax)) == 5 for ax in fig.axes)

    def test_bars_show_the_difference_to_the_reference(self):
        fig = F.fold_stability(self._table())
        heights = [bar.get_height() for bar in _bars(fig.axes[0])]
        assert heights == pytest.approx([-0.1, -0.1, 0.1, -0.2, -0.1])

    def test_better_and_worse_folds_take_the_two_poles(self):
        fig = F.fold_stability(self._table())
        colors = [to_hex(bar.get_facecolor()) for bar in _bars(fig.axes[0])]
        assert colors == [F.BETTER, F.BETTER, F.WORSE, F.BETTER, F.BETTER]

    def test_the_title_counts_the_folds_won(self):
        fig = F.fold_stability(self._table())
        assert "4 of 5" in fig.axes[0].get_title(loc="left")

    def test_a_like_for_like_panel_is_added_when_the_run_has_it(self):
        """HAR fitted on logs sits low in variance terms; the adjusted one is the fair reference."""
        table = self._table()
        table["qlike_har_rv_adj"] = [-3.95, -3.95, -3.6, -4.1, -4.2]
        fig = F.fold_stability(table)
        assert len(fig.axes) == 3
        heights = [bar.get_height() for bar in _bars(fig.axes[1])]
        assert heights == pytest.approx([-0.05, 0.05, 0.1, -0.1, 0.1])
        assert "level-adjusted" in fig.axes[1].get_title(loc="left") and "2 of 5" in fig.axes[1].get_title(loc="left")
        assert "anchor" in fig.axes[2].get_title(loc="left")

    def test_the_most_extreme_fold_is_labelled_with_its_value(self):
        fig = F.fold_stability(self._table())
        assert [t.get_text() for t in fig.axes[0].texts] == ["-0.20"]

    def test_a_small_difference_keeps_a_third_decimal(self):
        fig = F.fold_stability(self._table())                 # model minus anchor: at most 0.01 either way
        assert [t.get_text() for t in fig.axes[1].texts] == ["-0.010"]


class TestForecastCalibration:
    def _data(self):
        rng = np.random.default_rng(0)
        realised = rng.normal(-1.9, 0.5, 2000)
        return {"Model": realised + rng.normal(0, 0.1, 2000), "HAR-RV": realised + rng.normal(0, 0.3, 2000)}, realised

    def test_one_line_per_forecast_and_a_diagonal(self):
        forecasts, realised = self._data()
        ax = F.forecast_calibration(forecasts, realised, n_bins=10).axes[0]
        assert [line.get_label() for line in _lines(ax)] == ["Model", "HAR-RV"]
        assert any(str(line.get_label()) == "ref:perfect" for line in ax.get_lines())

    def test_points_compare_the_forecast_with_realised_variance(self):
        """A forecast trained on QLIKE is calibrated when realised VARIANCE averages to the forecast variance."""
        forecasts, realised = self._data()
        ax = F.forecast_calibration(forecasts, realised, n_bins=10).axes[0]
        x, y = _lines(ax)[0].get_data()
        assert len(x) == 10
        first_bin = np.argsort(forecasts["Model"])[:200]
        rms = lambda log_vol: 0.5 * np.log(np.mean(np.exp(2 * log_vol)))            # noqa: E731
        assert x[0] == pytest.approx(rms(forecasts["Model"][first_bin])) and y[0] == pytest.approx(rms(realised[first_bin]))

    def test_a_forecast_at_the_variance_level_lies_on_the_diagonal(self):
        rng = np.random.default_rng(1)
        log_sigma = rng.normal(-1.9, 0.4, 20000)
        realised = log_sigma + 0.5 * np.log(rng.chisquare(21, 20000) / 21)          # realised vol around the true sigma
        x, y = _lines(F.forecast_calibration({"True sigma": log_sigma}, realised, n_bins=5).axes[0])[0].get_data()
        assert np.abs(y - x).max() < 0.03

    def test_the_first_forecast_is_emphasised(self):
        forecasts, realised = self._data()
        lines = _lines(F.forecast_calibration(forecasts, realised).axes[0])
        assert to_hex(lines[0].get_color()) == F.SERIES[0] and to_hex(lines[1].get_color()) == F.MUTED

    def test_a_legend_names_both(self):
        forecasts, realised = self._data()
        legend = F.forecast_calibration(forecasts, realised).axes[0].get_legend()
        assert [t.get_text() for t in legend.get_texts()][:2] == ["Model", "HAR-RV"]


class TestAnchorWeights:
    def _table(self, columns=("log_rv5", "log_rv21", "log_rv63", "abs_r1", "log_iv21", "term_slope")):
        table = pd.DataFrame({"fold": range(4), "test_start": ["2020-01-02", "2020-04-01", "2020-07-01", "2020-10-01"]})
        for i, name in enumerate(columns):
            table[name] = np.nan if name == "term_slope" else 0.1 * i + np.arange(4) * 0.01
        table["intercept"] = 0.03
        table["level_shift"] = 0.1
        return table

    def test_one_line_per_feature_the_anchor_uses(self):
        ax = F.anchor_weights(self._table()).axes[0]
        assert sorted(line.get_label() for line in _lines(ax)) == sorted(["log_rv5", "log_rv21", "log_rv63", "abs_r1", "log_iv21"])

    def test_colour_follows_the_feature_not_the_column_order(self):
        first = {l.get_label(): to_hex(l.get_color()) for l in _lines(F.anchor_weights(self._table()).axes[0])}
        shuffled = self._table(columns=("log_iv21", "abs_r1", "log_rv63", "log_rv21", "log_rv5", "term_slope"))
        second = {l.get_label(): to_hex(l.get_color()) for l in _lines(F.anchor_weights(shuffled).axes[0])}
        assert first == second and first["log_iv21"] == F.SERIES[0] and len(set(first.values())) == 5

    def test_a_legend_lists_the_features(self):
        legend = F.anchor_weights(self._table()).axes[0].get_legend()
        assert len(legend.get_texts()) == 5


class TestGateHeatmap:
    def _gate(self):
        values = np.full((6, 6), 0.05) + np.eye(6) * 0.70
        return pd.DataFrame(values, index=REGIMES, columns=[f"expert_{r}" for r in REGIMES])

    def test_a_six_by_six_grid_labelled_with_the_regimes(self):
        ax = F.gate_heatmap(self._gate()).axes[0]
        assert ax.images[0].get_array().shape == (6, 6)
        assert [t.get_text() for t in ax.get_yticklabels()] == [r.replace("_", " ") for r in REGIMES]

    def test_every_cell_prints_its_weight(self):
        ax = F.gate_heatmap(self._gate()).axes[0]
        cells = [t.get_text() for t in ax.texts]
        assert len(cells) == 36 and cells.count("0.75") == 6 and cells.count("0.05") == 30

    def test_the_colour_scale_runs_from_zero_to_one(self):
        image = F.gate_heatmap(self._gate()).axes[0].images[0]
        assert image.get_clim() == (0.0, 1.0)


class TestCorrectionSize:
    def test_two_lines_on_one_axis(self):
        table = pd.DataFrame({"test_start": pd.date_range("2020-01-01", periods=6, freq="QS"),
                              "mean_abs_correction": np.linspace(0.0, 0.03, 6), "expert_spread": np.linspace(0.0, 0.01, 6)})
        fig = F.correction_size(table, anchor_sd=0.5)
        assert len(fig.axes) == 1 and len(_lines(fig.axes[0])) == 2
        assert fig.axes[0].get_legend() is not None

    def test_the_anchor_scale_is_stated_not_drawn(self):
        table = pd.DataFrame({"test_start": pd.date_range("2020-01-01", periods=6, freq="QS"),
                              "mean_abs_correction": np.linspace(0.0, 0.03, 6), "expert_spread": np.linspace(0.0, 0.01, 6)})
        ax = F.correction_size(table, anchor_sd=0.5).axes[0]
        assert ax.get_ylim()[1] < 0.1                                   # a 0.5 line would flatten the data
        assert "0.50" in ax.get_title(loc="left")


class TestSurfaceFigures:
    DAYS = [7, 14, 21, 30, 45, 60, 90, 120, 150, 180, 270, 365]

    def test_surface_attribution_is_a_grid_with_a_scale(self):
        heatmap = np.random.default_rng(0).random((12, 20))
        fig = F.surface_attribution(heatmap, self.DAYS, (0.8, 1.2))
        ax = fig.axes[0]
        assert ax.images[0].get_array().shape == (12, 20) and len(fig.axes) == 2       # the grid and its colour bar
        assert [t.get_text() for t in ax.get_yticklabels()] == [str(d) for d in self.DAYS]

    def test_short_maturities_are_at_the_bottom_and_labelled_as_such(self):
        heatmap = np.zeros((12, 20))
        heatmap[0] = 1.0                                   # row 0 of the surface is the 7-day bucket
        ax = F.surface_attribution(heatmap, self.DAYS, (0.8, 1.2)).axes[0]
        assert ax.images[0].origin == "lower" and not ax.yaxis_inverted()
        assert list(ax.get_yticks()) == list(range(12))
        assert [t.get_text() for t in ax.get_yticklabels()][0] == "7"
        assert np.array_equal(ax.images[0].get_array()[0], np.ones(20))

    def test_at_the_money_sits_where_the_log_grid_puts_it(self):
        ax = F.surface_attribution(np.ones((12, 20)), self.DAYS, (0.8, 1.2)).axes[0]
        ticks = dict(zip([t.get_text() for t in ax.get_xticklabels()], ax.get_xticks()))
        expected = (np.log(1.0) - np.log(0.8)) / (np.log(1.2) - np.log(0.8)) * 20 - 0.5       # 10.507, not 9.5
        assert ticks["1.00"] == pytest.approx(expected) and ticks["0.80"] == pytest.approx(-0.5)
        assert ticks["1.20"] == pytest.approx(19.5)

    def test_patch_axes_carry_the_patch_edges(self):
        rng = np.random.default_rng(0)
        fig = F.patch_importance(rng.random((4, 5)), rng.random((4, 5)), self.DAYS, (0.8, 1.2))
        for ax in fig.axes[:2]:
            assert ax.images[0].origin == "lower"
            assert list(ax.get_xticks()) == pytest.approx([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
            assert [t.get_text() for t in ax.get_xticklabels()] == ["0.80", "0.87", "0.94", "1.02", "1.11", "1.20"]
        assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["7–21", "30–60", "90–150", "180–365"]
        assert list(fig.axes[0].get_yticks()) == [0, 1, 2, 3]

    def test_the_moneyness_axis_spans_the_grid(self):
        fig = F.surface_attribution(np.ones((12, 20)), self.DAYS, (0.8, 1.2))
        labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert labels[0] == "0.80" and labels[-1] == "1.20"

    def test_patches_are_separated_on_both_axes(self):
        rng = np.random.default_rng(0)
        fig = F.patch_importance(rng.random((4, 5)), rng.random((4, 5)), self.DAYS, (0.8, 1.2))
        gaps = sum(len(c.get_segments()) for c in fig.axes[0].collections)
        assert gaps == 3 + 4                                   # between 4 rows and between 5 columns

    def test_patch_importance_shows_both_methods(self):
        rng = np.random.default_rng(0)
        fig = F.patch_importance(rng.random((4, 5)), rng.random((4, 5)), self.DAYS, (0.8, 1.2))
        panels = [ax for ax in fig.axes if ax.images]
        assert len(panels) == 2 and all(ax.images[0].get_array().shape == (4, 5) for ax in panels)
        assert all(len(ax.texts) == 20 for ax in panels)


class TestImportanceBars:
    def test_context_importance_ranks_the_features(self):
        grouped = {"iv_rank": 0.02, "regime": 0.01, "vix": 0.001, "hv_rank": 0.008}
        ax = F.context_importance(grouped).axes[0]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["iv_rank", "regime", "hv_rank", "vix"]
        assert [bar.get_width() for bar in _bars(ax)] == pytest.approx([0.02, 0.01, 0.008, 0.001])
        assert ax.yaxis_inverted()                                       # largest on top

    def test_one_hue_for_every_bar(self):
        ax = F.context_importance({"a": 3.0, "b": 2.0, "c": 1.0}).axes[0]
        assert {to_hex(bar.get_facecolor()) for bar in _bars(ax)} == {F.SERIES[0]}

    def test_input_block_effect_ranks_the_blocks(self):
        effects = pd.DataFrame({"block": ["surface", "returns", "vol_history", "market_state", "regime"],
                                "mean_abs_change": [0.012, 0.007, 0.015, 0.001, 0.0065], "max_abs_change": [0.1] * 5})
        ax = F.input_block_effect(effects, correction_mean_abs=0.034).axes[0]
        assert [t.get_text() for t in ax.get_yticklabels()][0] == "vol history"
        assert len(_bars(ax)) == 5 and len(ax.texts) == 5                # five bars, each with its value at the tip


class TestBacktestFigures:
    def _equity(self, n=600):
        rng = np.random.default_rng(0)
        basket = rng.normal(0.0005, 0.012, n)
        strategy = 0.6 * basket
        equity = np.cumprod(1 + strategy)
        return pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n), "equity": equity,
                             "underlying_ret": basket, "strategy_ret": strategy,
                             "drawdown": equity / np.maximum.accumulate(equity) - 1})

    def test_equity_and_drawdown_panels(self):
        fig = F.equity_curve(self._equity())
        assert len(fig.axes) == 2
        assert [line.get_label() for line in _lines(fig.axes[0])] == ["Overlay", "Equal-weight basket"]
        assert [line.get_label() for line in _lines(fig.axes[1])] == ["Overlay", "Equal-weight basket"]

    def test_the_basket_curve_compounds_the_basket_returns(self):
        equity = self._equity()
        basket_line = _lines(F.equity_curve(equity).axes[0])[1]
        assert basket_line.get_ydata()[-1] == pytest.approx(np.prod(1 + equity["underlying_ret"]))

    def test_rolling_sharpe_needs_a_full_window(self):
        equity = self._equity()
        ax = F.rolling_performance(equity, window=252).axes[0]
        y = _lines(ax)[0].get_ydata()
        assert np.isnan(y[:251]).all() and np.isfinite(y[251:]).all()
        window = equity["strategy_ret"].iloc[:252]
        assert y[251] == pytest.approx(window.mean() / window.std() * np.sqrt(252))


    def test_legends_name_the_two_strategies_only(self):
        equity = self._equity()
        for fig in (F.equity_curve(equity), F.rolling_performance(equity)):
            assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["Overlay", "Equal-weight basket"]


class TestStyle:
    """The house style holds for everything drawn, not only for the empty axes."""

    def _anchor_figure(self):
        table = pd.DataFrame({"test_start": ["2020-01-02", "2020-04-01", "2020-07-01"],
                              "log_iv21": [0.9, 0.92, 0.95], "log_rv21": [0.05, 0.06, 0.07]})
        return F.anchor_weights(table)

    def test_lines_are_two_points_wide(self):
        assert {line.get_linewidth() for line in _lines(self._anchor_figure().axes[0])} == {2.0}

    def test_text_is_in_the_ink_colours(self):
        ax = self._anchor_figure().axes[0]
        assert to_hex(ax.xaxis.label.get_color()) == F.INK_2
        assert {to_hex(t.get_color()) for t in ax.get_legend().get_texts()} == {F.INK}
        assert {to_hex(t.get_color()) for t in ax.get_xticklabels()} == {F.INK_2}

    def test_legends_have_no_box(self):
        assert self._anchor_figure().axes[0].get_legend().get_frame_on() is False


class TestSave:
    def test_writes_a_pdf_and_a_png(self, tmp_path):
        fig = F.context_importance({"a": 2.0, "b": 1.0})
        paths = F.save(fig, tmp_path / "v6", "context_importance")
        assert [p.name for p in paths] == ["context_importance.pdf", "context_importance.png"]
        assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
