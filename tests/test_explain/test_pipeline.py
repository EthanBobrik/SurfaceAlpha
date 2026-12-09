"""Tests for explain/pipeline.py — explaining one fold of a V6 run, and the tables across folds."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("shap", reason="shap package not installed")

N_INPUT = 11 + 5 + 6            # vol history, market state, regime one-hot
REGIMES = ["bull_quiet", "bull_volatile", "bear_quiet", "bear_volatile", "sideways_quiet", "sideways_volatile"]


class TestFoldWindow:
    def test_reads_the_dates_of_the_fold(self, tiny_run):
        from volregime.explain.pipeline import fold_window
        window = fold_window(tiny_run["run"], 1)
        expected = tiny_run["windows"][1]
        assert (window.train_start, window.train_end) == (expected["train_start"], expected["train_end"])
        assert (window.test_start, window.test_end) == (expected["test_start"], expected["test_end"])

    def test_a_fold_that_was_not_trained_is_reported(self, tiny_run):
        from volregime.explain.pipeline import fold_window
        with pytest.raises(FileNotFoundError, match="fold_9_summary.json"):
            fold_window(tiny_run["run"], 9)


class TestExplainedInputs:
    def test_layout_is_context_then_the_regime_one_hot(self, tiny_run):
        from volregime.explain.pipeline import explained_inputs
        subset = tiny_run["dataset"].get_subset(tiny_run["days"][0], tiny_run["days"][9])
        x = explained_inputs(subset)
        assert x.shape == (len(subset), N_INPUT)
        assert np.array_equal(x[:, 11:16], subset.arrays("market_state"))
        regime = subset.arrays("targets")[:, 2].astype(int)
        assert np.array_equal(x[:, 16:].argmax(axis=1), regime) and np.allclose(x[:, 16:].sum(axis=1), 1.0)

    def test_missing_context_values_take_the_fill(self, tiny_run):
        from volregime.explain.pipeline import explained_inputs
        holes = np.isnan(tiny_run["dataset"].arrays("vol_history"))
        assert holes.any()                                                    # the fixture has holes, in column 2
        fill = np.arange(16, dtype=np.float32) + 100.0
        x = explained_inputs(tiny_run["dataset"], fill=fill)
        assert np.isfinite(x).all() and np.all(x[:, :11][holes] == 102.0)

    def test_a_filled_row_is_explained_as_the_model_treats_the_missing_value(self, tiny_run):
        """SHAP's function on a row with a hole must equal the model on the raw row (hole = training mean)."""
        from volregime.explain.pipeline import context_fill, explained_inputs, model_inputs
        from volregime.explain.shap_tabular import _ContextWrapper
        from volregime.training.ensemble import FoldEnsemble
        ensemble = FoldEnsemble(tiny_run["cfg"], fold_idx=1, output_dir=str(tiny_run["run"]), device="cpu")
        ensemble.load_members()
        model = ensemble.as_module().eval()
        inputs = model_inputs(tiny_run["dataset"])
        rows = inputs.rows(np.isnan(inputs.vol_history).any(axis=1))
        assert len(rows) > 3
        surface, returns, anchors = (torch.from_numpy(getattr(rows, name)[:1]) for name in ("surface", "returns", "anchors"))
        n = len(rows)
        with torch.no_grad():
            direct = model(surface.expand(n, -1, -1, -1), returns.expand(n, -1, -1), torch.from_numpy(rows.vol_history),
                           torch.from_numpy(rows.market_state), anchors=anchors.expand(n, -1),
                           regime=torch.from_numpy(rows.regime))["rv_residual"]
            wrapped = _ContextWrapper(model, surface, returns, anchors_baseline=anchors)(
                torch.from_numpy(explained_inputs(rows, fill=context_fill(model)))).squeeze(-1)
        assert torch.allclose(wrapped, direct, atol=1e-6)


@pytest.fixture(scope="module")
def explained(tiny_run, tmp_path_factory):
    from volregime.explain.pipeline import explain_fold
    out_dir = tmp_path_factory.mktemp("explain_out")
    summary = explain_fold(tiny_run["cfg"], tiny_run["dataset"], tiny_run["run"], fold=1, out_dir=out_dir,
                           n_background=24, n_explain=12, n_surface=8, n_shap_samples=400, seed=0, device="cpu")
    return {"summary": summary, "out": out_dir}


class TestExplainFold:
    def test_writes_the_documented_files(self, explained):
        from volregime.explain.pipeline import OUTPUT_FILES
        written = {p.name for p in explained["out"].iterdir()}
        assert written == set(OUTPUT_FILES)
        assert json.loads((explained["out"] / "summary.json").read_text()) == explained["summary"]

    def test_shap_values_cover_context_and_regime(self, explained):
        values = np.load(explained["out"] / "shap_values.npy")
        inputs = np.load(explained["out"] / "shap_inputs.npy")
        assert values.shape == inputs.shape == (12, N_INPUT) and np.isfinite(values).all()
        importance = json.loads((explained["out"] / "shap_importance.json").read_text())
        assert importance["output"] == "rv_residual"
        assert "regime" in importance["grouped"] and len(importance["grouped"]) == 17
        assert len(importance["columns"]) == N_INPUT and "regime=bear_volatile" in importance["columns"]

    def test_explained_rows_come_from_the_test_window_only(self, explained, tiny_run):
        window = tiny_run["windows"][1]
        rows = pd.read_csv(explained["out"] / "shap_rows.csv")
        assert len(rows) == 12
        assert rows["date"].min() >= window["test_start"] and rows["date"].max() <= window["test_end"]
        assert explained["summary"]["explained"]["last_date"] <= window["test_end"]

    def test_the_background_comes_from_the_training_window_only(self, explained, tiny_run):
        background = explained["summary"]["background"]
        assert background["n"] == 24 and background["last_date"] <= tiny_run["windows"][1]["train_end"]

    def test_shap_rows_carry_the_forecast_pieces(self, explained):
        rows = pd.read_csv(explained["out"] / "shap_rows.csv")
        assert {"date", "symbol", "regime", "rv_anchor", "rv_residual", "rv_forecast"} <= set(rows.columns)
        assert np.allclose(rows["rv_anchor"] + rows["rv_residual"], rows["rv_forecast"], atol=1e-5)

    def test_shap_values_add_up_to_the_correction(self, explained):
        """Expected gradients: sum of a row's values = its correction minus the background mean (up to sampling)."""
        values = np.load(explained["out"] / "shap_values.npy")
        rows = pd.read_csv(explained["out"] / "shap_rows.csv")
        check = explained["summary"]["shap"]
        explained_part = rows["rv_residual_at_baseline"] - check["base_value"]
        gap = np.abs(values.sum(axis=1) - explained_part).mean()
        assert check["mean_additivity_gap"] == pytest.approx(gap, rel=1e-4, abs=1e-6)
        # ... and the values really are an attribution of that function, not just numbers of the right shape
        assert gap < 0.35 * np.abs(explained_part).mean()
        assert np.corrcoef(values.sum(axis=1), explained_part)[0, 1] > 0.9

    def test_summary_says_which_function_shap_explains_and_how_far_it_is_from_the_correction(self, explained):
        """SHAP holds the surface and the returns at their training average, so it explains a stand-in for the correction."""
        rows = pd.read_csv(explained["out"] / "shap_rows.csv")
        check = explained["summary"]["shap"]
        assert "training average" in check["explains"] and "surface" in check["explains"] and "returns" in check["explains"]
        gap = (rows["rv_residual"] - rows["rv_residual_at_baseline"]).abs().mean()
        assert check["mean_abs_gap_to_the_correction"] == pytest.approx(gap, rel=1e-4, abs=1e-6)
        assert check["correlation_with_the_correction"] == pytest.approx(
            np.corrcoef(rows["rv_residual"], rows["rv_residual_at_baseline"])[0, 1], abs=1e-4)

    def test_summary_says_how_large_the_correction_is(self, explained, tiny_run):
        scale = explained["summary"]["scale"]
        window = tiny_run["windows"][1]
        assert scale["n_test_rows"] == len(tiny_run["dataset"].get_subset(window["test_start"], window["test_end"]))
        assert scale["anchor_sd"] > 0 and scale["correction_sd"] > 0 and scale["correction_mean_abs"] > 0

    def test_anchor_tables(self, explained):
        coefficients = pd.read_csv(explained["out"] / "anchor_coefficients.csv")
        contributions = pd.read_csv(explained["out"] / "anchor_contributions.csv")
        assert coefficients["tier"].tolist() == list(range(len(coefficients)))
        assert set(contributions["feature"]) == {"log_rv5", "log_rv21", "log_rv63", "abs_r1", "log_iv21"}
        assert contributions["share"].sum() == pytest.approx(1.0)

    def test_gate_table_is_the_average_of_the_members(self, explained, tiny_run):
        from volregime.explain.anchor_explain import gate_table
        from volregime.training.ensemble import FoldEnsemble
        ensemble = FoldEnsemble(tiny_run["cfg"], fold_idx=1, output_dir=str(tiny_run["run"]), device="cpu")
        ensemble.load_members()
        expected = gate_table([m.regime_gate for m in ensemble.members])
        saved = pd.read_csv(explained["out"] / "gate_table.csv", index_col=0)
        assert list(saved.index) == REGIMES and np.allclose(saved.to_numpy(), expected.to_numpy(), atol=1e-6)

    def test_surface_maps_have_the_surface_shape(self, explained):
        assert np.load(explained["out"] / "surface_heatmap.npy").shape == (12, 20)
        assert np.load(explained["out"] / "surface_channel_saliency.npy").shape == (6, 12, 20)
        assert np.load(explained["out"] / "patch_importance.npy").shape == (4, 5)
        rollout = np.load(explained["out"] / "attention_rollout.npy")
        assert rollout.shape == (4, 5) and rollout.sum() == pytest.approx(1.0, abs=1e-4)

    def test_block_effects_list_every_input(self, explained):
        effects = pd.read_csv(explained["out"] / "input_block_effect.csv")
        assert effects["block"].tolist() == ["surface", "returns", "vol_history", "market_state", "regime"]
        assert (effects["mean_abs_change"] > 0).all() and (effects["max_abs_change"] >= effects["mean_abs_change"]).all()

    def test_correction_by_regime_counts_every_test_row(self, explained):
        by_regime = pd.read_csv(explained["out"] / "correction_by_regime.csv")
        assert by_regime["regime"].tolist() == REGIMES
        assert by_regime["n"].sum() == explained["summary"]["scale"]["n_test_rows"]

    def test_the_same_seed_explains_the_same_rows(self, explained, tiny_run, tmp_path):
        from volregime.explain.pipeline import explain_fold
        explain_fold(tiny_run["cfg"], tiny_run["dataset"], tiny_run["run"], fold=1, out_dir=tmp_path,
                     n_background=24, n_explain=12, n_surface=8, n_shap_samples=30, seed=0, device="cpu")
        first = pd.read_csv(explained["out"] / "shap_rows.csv")
        again = pd.read_csv(tmp_path / "shap_rows.csv")
        assert first[["date", "symbol"]].equals(again[["date", "symbol"]])

    def test_asking_for_more_rows_than_there_are_uses_them_all(self, tiny_run, tmp_path):
        from volregime.explain.pipeline import explain_fold
        summary = explain_fold(tiny_run["cfg"], tiny_run["dataset"], tiny_run["run"], fold=0, out_dir=tmp_path,
                               n_background=10_000, n_explain=10_000, n_surface=4, n_shap_samples=10, device="cpu")
        window = tiny_run["windows"][0]
        dataset = tiny_run["dataset"]
        assert summary["background"]["n"] == len(dataset.get_subset(window["train_start"], window["train_end"]))
        assert summary["explained"]["n"] == len(dataset.get_subset(window["test_start"], window["test_end"]))


class TestMemberCount:
    def test_a_fold_with_a_missing_member_is_refused(self, tiny_run, tmp_path):
        """Explaining two of three members would explain a model that never produced the saved forecast."""
        import json
        import shutil
        from volregime.explain.pipeline import explain_fold
        run = tmp_path / "run"
        shutil.copytree(tiny_run["run"], run)
        summary_path = run / "outputs" / "fold_0_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["members"] = [{"seed": 1}, {"seed": 2}, {"seed": 3}]
        summary_path.write_text(json.dumps(summary))
        with pytest.raises(ValueError, match="2 of the 3 members"):
            explain_fold(tiny_run["cfg"], tiny_run["dataset"], run, fold=0, out_dir=tmp_path / "out",
                         n_background=8, n_explain=4, n_surface=2, n_shap_samples=5, device="cpu")


class TestBlockEffect:
    def test_an_input_the_model_ignores_has_no_effect(self, tiny_run):
        from volregime.explain.pipeline import block_effects, model_inputs
        from volregime.training.ensemble import FoldEnsemble
        ensemble = FoldEnsemble(tiny_run["cfg"], fold_idx=0, output_dir=str(tiny_run["run"]), device="cpu")
        ensemble.load_members()
        model = ensemble.as_module()
        window = tiny_run["windows"][0]
        train = tiny_run["dataset"].get_subset(window["train_start"], window["train_end"])
        test = tiny_run["dataset"].get_subset(window["test_start"], window["test_end"])
        with torch.no_grad():                           # cut the returns encoder out of every member
            for member in model.members:
                for parameter in member.returns_encoder.parameters():
                    parameter.zero_()
        effects = block_effects(model, model_inputs(test), model_inputs(train)).set_index("block")
        assert effects.loc["returns", "mean_abs_change"] == pytest.approx(0.0, abs=1e-7)
        assert effects.loc["surface", "mean_abs_change"] > 0


class TestAcrossFolds:
    def test_one_anchor_row_per_fold(self, tiny_run):
        from volregime.explain.pipeline import across_folds
        anchors, _ = across_folds(tiny_run["cfg"], tiny_run["run"], device="cpu")
        assert anchors["fold"].tolist() == [0, 1]
        assert anchors["test_start"].tolist() == [tiny_run["windows"][k]["test_start"] for k in (0, 1)]
        assert {"log_rv21", "log_iv21", "intercept", "level_shift"} <= set(anchors.columns)
        assert anchors["log_iv21"].between(0.2, 1.0).all()            # the fixture's target loads 0.6 on implied vol

    def test_each_anchor_row_names_the_tier_it_shows(self, tiny_run):
        from volregime.explain.pipeline import across_folds
        anchors, _ = across_folds(tiny_run["cfg"], tiny_run["run"], device="cpu")
        assert anchors["tier"].tolist() == [0, 0]

    def test_gate_tables_come_in_long_form(self, tiny_run):
        from volregime.explain.pipeline import across_folds
        _, gates = across_folds(tiny_run["cfg"], tiny_run["run"], device="cpu")
        assert list(gates.columns) == ["fold", "regime", "expert", "weight"] and len(gates) == 2 * 6 * 6
        assert np.allclose(gates.groupby(["fold", "regime"])["weight"].sum(), 1.0, atol=1e-5)

    def test_a_run_without_checkpoints_is_reported(self, tiny_run, tmp_path):
        from volregime.explain.pipeline import across_folds
        with pytest.raises(FileNotFoundError, match="No fold checkpoints"):
            across_folds(tiny_run["cfg"], tmp_path, device="cpu")


class TestTrainedFolds:
    def test_lists_the_folds_that_have_checkpoints(self, tiny_run):
        from volregime.explain.pipeline import trained_folds
        assert trained_folds(tiny_run["run"]) == [0, 1]

    def test_folds_are_in_numeric_order(self, tmp_path):
        from volregime.explain.pipeline import trained_folds
        for fold in (10, 2, 1):
            (tmp_path / "outputs" / "checkpoints" / f"fold_{fold}").mkdir(parents=True)
        assert trained_folds(tmp_path) == [1, 2, 10]

    def test_a_run_without_checkpoints_has_none(self, tmp_path):
        from volregime.explain.pipeline import trained_folds
        assert trained_folds(tmp_path) == []
