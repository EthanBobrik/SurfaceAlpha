"""Tests for viz/run.py — the figure set made from the files a run saved."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap", reason="shap package not installed")

EXPLAIN_FIGURES = {"anchor_weights", "gate_table", "surface_attribution", "patch_importance",
                   "context_importance", "input_block_effect"}
FORECAST_FIGURES = {"fold_stability", "forecast_calibration", "correction_size"}
BACKTEST_FIGURES = {"equity_curve", "rolling_performance"}
DATA_CFG = {"surface": {"maturity_buckets": [7, 14, 21, 30, 45, 60, 90, 120, 150, 180, 270, 365]},
            "moneyness": {"min": 0.8, "max": 1.2}}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _write_predictions(folder):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for fold in (0, 1):
        dates = (pd.bdate_range("2020-06-01", periods=40) + pd.DateOffset(months=3 * fold)).strftime("%Y-%m-%d")
        target = rng.normal(-1.9, 0.4, 40)
        anchor = target + rng.normal(0, 0.15, 40)
        preds = pd.DataFrame({"date": dates, "symbol": "AAA", "target_rv": target, "rv_anchor": anchor,
                              "rv_pred": anchor + rng.normal(0.01, 0.02, 40)})
        for k in range(6):
            preds[f"expert_{k}"] = preds["rv_pred"] + rng.normal(0, 0.01, 40)
        preds.to_parquet(folder / f"fold_{fold}_test_preds.parquet", index=False)
        pd.DataFrame({"date": dates, "symbol": "AAA", "target_rv": target,
                      "har_rv": target + rng.normal(0, 0.3, 40)}).to_parquet(folder / f"fold_{fold}_baseline_preds.parquet", index=False)


def _write_backtest(folder):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    basket = rng.normal(0.0005, 0.012, 300)
    pd.DataFrame({"date": pd.bdate_range("2020-06-01", periods=300).strftime("%Y-%m-%d"),
                  "equity": np.cumprod(1 + 0.6 * basket), "underlying_ret": basket,
                  "strategy_ret": 0.6 * basket}).to_csv(folder / "equity_curve.csv", index=False)


@pytest.fixture(scope="module")
def saved_run(tiny_run, tmp_path_factory):
    """A run folder holding what the explain script, the walk-forward run and the backtest save."""
    from volregime.explain.pipeline import across_folds, explain_fold
    run = tmp_path_factory.mktemp("saved_run")
    explain_dir = run / "outputs" / "explain"
    explain_dir.mkdir(parents=True)
    anchors, gates = across_folds(tiny_run["cfg"], tiny_run["run"], device="cpu")
    anchors.to_csv(explain_dir / "anchor_by_fold.csv", index=False)
    gates.to_csv(explain_dir / "gate_by_fold.csv", index=False)
    for fold in (0, 1):
        explain_fold(tiny_run["cfg"], tiny_run["dataset"], tiny_run["run"], fold=fold, out_dir=explain_dir / f"fold_{fold}",
                     n_background=16, n_explain=8, n_surface=4, n_shap_samples=10, device="cpu")
    _write_predictions(run / "outputs" / "predictions")
    _write_backtest(run / "outputs" / "backtest")
    return run


class TestMakeFigures:
    def test_every_figure_is_written_as_pdf_and_png(self, saved_run, tmp_path):
        from volregime.viz.run import FIGURES, make_figures
        written, skipped = make_figures(saved_run, tmp_path, DATA_CFG)
        assert set(written) == set(FIGURES) == EXPLAIN_FIGURES | FORECAST_FIGURES | BACKTEST_FIGURES and not skipped
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{n}.{ext}" for n in FIGURES for ext in ("pdf", "png"))

    def test_the_last_explained_fold_is_used_unless_one_is_named(self, saved_run, tmp_path):
        from volregime.viz.run import explained_fold
        assert explained_fold(saved_run) == 1
        assert explained_fold(saved_run, 0) == 0
        with pytest.raises(FileNotFoundError, match="fold_5"):
            explained_fold(saved_run, 5)

    def test_figures_without_their_inputs_are_skipped_and_named(self, saved_run, tmp_path):
        import shutil
        from volregime.viz.run import make_figures
        partial = tmp_path / "run"
        shutil.copytree(saved_run, partial)
        shutil.rmtree(partial / "outputs" / "backtest")
        written, skipped = make_figures(partial, tmp_path / "figs", DATA_CFG)
        assert set(skipped) == BACKTEST_FIGURES and all("backtest" in reason for reason in skipped.values())
        assert set(written) == EXPLAIN_FIGURES | FORECAST_FIGURES

    def test_a_run_that_was_not_explained_still_gets_the_forecast_figures(self, saved_run, tmp_path):
        import shutil
        from volregime.viz.run import make_figures
        partial = tmp_path / "run"
        shutil.copytree(saved_run, partial)
        shutil.rmtree(partial / "outputs" / "explain")
        written, skipped = make_figures(partial, tmp_path / "figs", DATA_CFG)
        assert set(skipped) == EXPLAIN_FIGURES and all("explain" in reason for reason in skipped.values())
        assert set(written) == FORECAST_FIGURES | BACKTEST_FIGURES
