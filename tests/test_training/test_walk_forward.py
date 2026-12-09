"""Tests for training/walk_forward.py — FoldSpec and WalkForwardOrchestrator."""

import numpy as np
import pytest
from dataclasses import fields
from unittest.mock import MagicMock

from volregime.training.walk_forward import FoldSpec, WalkForwardOrchestrator


class TestFoldSpec:
    def test_construction(self):
        spec = FoldSpec(
            fold_idx=0,
            train_start="2020-01-01", train_end="2021-12-31",
            embargo_start="2022-01-01", embargo_end="2022-01-07",
            val_start="2022-01-10", val_end="2022-03-31",
            test_start="2022-04-01", test_end="2022-06-30",
        )
        assert spec.fold_idx == 0
        assert spec.train_end < spec.embargo_start
        assert spec.embargo_end < spec.val_start
        assert spec.val_end < spec.test_start

    def test_all_fields_present(self):
        expected = {"fold_idx", "train_start", "train_end", "embargo_start",
                    "embargo_end", "val_start", "val_end", "test_start", "test_end"}
        assert {f.name for f in fields(FoldSpec)} == expected


WF_CFG = {
    "training": {
        "walk_forward": {
            "train_window_days": 100,
            "val_window_days":    20,
            "test_window_days":   20,
            "embargo_days":        5,
            "step_days":          20,
            "num_folds":           4,
            "mode":           "expanding",
        }
    }
}


def _mock_dataset(n_dates=300):
    from datetime import date, timedelta
    start = date(2020, 1, 2)
    dates = [str(start + timedelta(days=i)) for i in range(n_dates)]
    ds = MagicMock()
    ds.get_dates.return_value = dates
    return ds, dates


class TestComputeFoldSpecs:
    def test_returns_list_of_fold_specs(self):
        ds, _ = _mock_dataset()
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert all(isinstance(s, FoldSpec) for s in specs)

    def test_correct_number_of_folds(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert len(specs) == 4

    def test_fewer_folds_when_dataset_short(self):
        ds, _ = _mock_dataset(160)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert len(specs) < 4

    def test_fold_indices_sequential(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert [s.fold_idx for s in specs] == list(range(len(specs)))

    def test_date_ordering_within_fold(self):
        ds, _ = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            assert spec.train_start <= spec.train_end
            assert spec.train_end   <  spec.embargo_start
            assert spec.embargo_end <  spec.val_start
            assert spec.val_end     <  spec.test_start
            assert spec.test_start  <= spec.test_end

    def test_embargo_width(self):
        ds, dates = _mock_dataset(400)
        embargo_days = WF_CFG["training"]["walk_forward"]["embargo_days"]
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            start_idx = dates.index(spec.embargo_start)
            end_idx   = dates.index(spec.embargo_end)
            assert (end_idx - start_idx + 1) == embargo_days

    def test_test_windows_non_overlapping(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        for i in range(1, len(specs)):
            assert specs[i].test_start > specs[i - 1].test_end

    def test_expanding_mode_train_start_is_first_date(self):
        ds, dates = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            assert spec.train_start == dates[0]

    def test_rolling_mode_train_start_advances(self):
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"]["mode"] = "rolling"
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs()
        if len(specs) >= 2:
            assert specs[1].train_start > specs[0].train_start


class TestFirstTestDate:
    """walk_forward.first_test_date pins the test windows to the calendar."""

    def _specs(self, dates, first_test_date):
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"]["first_test_date"] = first_test_date
        ds = MagicMock()
        ds.get_dates.return_value = dates
        return WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs()

    def test_first_fold_starts_on_the_pinned_date(self):
        _, dates = _mock_dataset(400)
        specs = self._specs(dates, dates[200])
        assert specs[0].test_start == dates[200]
        assert specs[1].test_start == dates[220]

    def test_older_history_does_not_move_the_test_windows(self):
        _, dates = _mock_dataset(400)
        short = self._specs(dates[50:], dates[200])
        long = self._specs(dates, dates[200])
        assert [(s.test_start, s.test_end) for s in short] == [(s.test_start, s.test_end) for s in long]
        assert [(s.val_start, s.val_end) for s in short] == [(s.val_start, s.val_end) for s in long]
        assert long[0].train_start == dates[0] and short[0].train_start == dates[50]
        assert long[0].train_end == short[0].train_end

    def test_a_date_between_trading_days_uses_the_next_one(self):
        _, dates = _mock_dataset(400)
        thinned = dates[:200] + dates[203:]            # dates[200..202] are not trading days
        assert self._specs(thinned, dates[201])[0].test_start == dates[203]

    def test_too_little_history_is_an_error(self):
        _, dates = _mock_dataset(400)
        with pytest.raises(ValueError, match="first_test_date"):
            self._specs(dates, dates[60])              # needs 100 + 5 + 20 days before the first test day


class TestMoreFolds:
    """A later run with a higher fold count (the holdout) must be a pure continuation of the earlier folds."""

    def _specs(self, num_folds, n_dates=400):
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"].update(num_folds=num_folds, val_test_gap_days=5)
        ds, dates = _mock_dataset(n_dates)
        cfg["training"]["walk_forward"]["first_test_date"] = dates[200]
        return WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs(), dates

    def test_the_earlier_folds_are_unchanged(self):
        four, _ = self._specs(4)
        seven, _ = self._specs(7)
        assert seven[:4] == four and len(seven) == 7

    def test_the_next_fold_tests_the_days_right_after_the_last_one(self):
        specs, dates = self._specs(7)
        assert dates.index(specs[4].test_start) == dates.index(specs[3].test_end) + 1
        assert dates.index(specs[4].train_end) - dates.index(specs[3].train_end) == 20      # step_days

    def test_a_window_that_does_not_fit_is_not_a_fold(self):
        specs, dates = self._specs(99, n_dates=290)       # days 200..289: four whole windows of 20, then 10 left over
        assert len(specs) == 4 and specs[-1].test_end == dates[279]


class TestValTestGap:
    """walk_forward.val_test_gap_days leaves days out between validation and test."""

    def _specs(self, gap, n_dates=400, first_test_date=None):
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"]["val_test_gap_days"] = gap
        ds, dates = _mock_dataset(n_dates)
        if first_test_date is not None:
            cfg["training"]["walk_forward"]["first_test_date"] = dates[first_test_date]
        return WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs(), dates

    def test_gap_between_validation_and_test(self):
        specs, dates = self._specs(gap=7)
        for spec in specs:
            assert dates.index(spec.test_start) - dates.index(spec.val_end) == 7 + 1

    def test_no_gap_by_default(self):
        ds, dates = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            assert dates.index(spec.test_start) - dates.index(spec.val_end) == 1

    def test_window_widths_are_unchanged(self):
        specs, dates = self._specs(gap=7)
        wf = WF_CFG["training"]["walk_forward"]
        for spec in specs:
            assert dates.index(spec.val_end) - dates.index(spec.val_start) + 1 == wf["val_window_days"]
            assert dates.index(spec.val_start) - dates.index(spec.train_end) == wf["embargo_days"] + 1

    def test_pinned_test_windows_do_not_move_with_the_gap(self):
        without, _ = self._specs(gap=0, first_test_date=200)
        with_gap, _ = self._specs(gap=7, first_test_date=200)
        assert [(s.test_start, s.test_end) for s in without] == [(s.test_start, s.test_end) for s in with_gap]
        assert with_gap[0].train_end < without[0].train_end          # the gap comes out of the training side

    def test_labels_cannot_reach_the_next_window(self):
        # with both gaps equal to the 21-day horizon, the label of the last training day ends before
        # validation starts, and the label of the last validation day ends before the test starts
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"].update(embargo_days=21, val_test_gap_days=21)
        ds, dates = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs():
            assert dates.index(spec.train_end) + 21 < dates.index(spec.val_start)
            assert dates.index(spec.val_end) + 21 < dates.index(spec.test_start)

    def test_the_gap_counts_towards_the_history_needed(self):
        with pytest.raises(ValueError, match="first_test_date"):
            self._specs(gap=10, first_test_date=130)                  # 100 + 5 + 20 + 10 = 135 days needed


# ── end to end on a small synthetic dataset ──

E2E_MODEL = {
    "surface_encoder": {"num_input_channels": 6, "patch_size_h": 3, "patch_size_w": 4, "embed_dim": 16,
                        "num_heads": 2, "num_layers": 1, "mlp_ratio": 2.0, "dropout": 0.0},
    "returns_encoder": {"backbone": "gru", "input_dim": 6, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0},
    "context_encoder": {"vol_history_dim": 11, "macro_dim": 5, "vol_hidden_dim": 8, "macro_hidden_dim": 8,
                        "output_dim": 8, "dropout": 0.0},
    "fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
    "output_heads": {"tail_head": {"hidden_dim": 8, "num_layers": 1}},
    "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1},
}
E2E_TRAINING = {
    "optimizer": {"learning_rate": 0.001, "weight_decay": 0.0},
    "scheduler": {"name": "cosine", "warmup_epochs": 0},
    "batch_size": 64, "num_epochs": 2, "gradient_clip_norm": 1.0,
    "warm_start": {"enabled": True, "num_epochs": 1, "patience": 1, "learning_rate": 0.0005},
    "early_stopping": {"enabled": True, "patience": 2, "min_delta": 0.0},
    "loss": {"vol": "qlike"}, "loss_weights": {"lambda_vol": 1.0, "lambda_tail": 0.1},
    "walk_forward": {"num_folds": 2, "train_window_days": 100, "val_window_days": 20, "test_window_days": 20,
                     "mode": "expanding", "embargo_days": 5, "val_test_gap_days": 5, "step_days": 20},
    "ensemble": {"enabled": True, "num_members": 2, "seeds": [1, 2, 3]},
    "baselines": {"persistence": True, "har_rv": True, "har_iv": True},
}


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    """Two symbols x 200 days of synthetic samples, then a 2-fold, 2-seed walk-forward run."""
    import numpy as np
    import pandas as pd
    from volregime.data.dataset import SurfaceAlphaDataset

    root = tmp_path_factory.mktemp("wf_e2e")
    processed = root / "processed"
    (processed / "arrays").mkdir(parents=True)
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=200).strftime("%Y-%m-%d")
    frames = []
    for symbol in ("AAA", "BBB"):
        n = len(days)
        anchors = rng.normal(size=(n, 8)).astype(np.float32)
        anchors[:, :3] = anchors[:, :3] * 0.3 - 3.0
        anchors[:, 4] = anchors[:, 4] * 0.3 - 2.9
        anchors[rng.random(n) < 0.05, 4] = np.nan                    # some days without implied vol
        log_rv = 0.3 * anchors[:, 1] + 0.6 * np.nan_to_num(anchors[:, 4], nan=-2.9) - 0.3 + rng.normal(0, 0.2, n)
        targets = np.stack([log_rv, rng.random(n) < 0.1, rng.integers(0, 6, n)], axis=1).astype(np.float32)
        surface = np.abs(rng.normal(0.3, 0.05, size=(n, 6, 12, 20))).astype(np.float32)
        returns = rng.normal(0, 0.01, size=(n, 60, 6)).astype(np.float32)
        returns[:, :, 3] = np.abs(returns[:, :, 3]) + 0.01            # rv_21 column must be positive
        np.savez(processed / "arrays" / f"{symbol}.npz", surface=surface, returns=returns,
                 vol_history=rng.normal(size=(n, 11)).astype(np.float32),
                 market_state=np.abs(rng.normal(1, 0.2, size=(n, 5))).astype(np.float32),
                 anchors=anchors, targets=targets)
        frames.append(pd.DataFrame({"date": days, "symbol": symbol, "row": np.arange(n)}))
    pd.concat(frames).sort_values(["date", "symbol"]).to_parquet(processed / "sample_index.parquet", index=False)

    dataset = SurfaceAlphaDataset(processed / "sample_index.parquet", processed)
    cfg = {"seed": 7, "model": E2E_MODEL, "training": E2E_TRAINING, "data": {"targets": {"forward_horizon": 21}}}
    orchestrator = WalkForwardOrchestrator(cfg, dataset, output_dir=str(root / "run"))
    results = orchestrator.run()
    return {"root": root / "run", "results": results, "dataset": dataset, "specs": orchestrator.compute_fold_specs()}


class TestWalkForwardRun:
    def _preds(self, e2e, fold, kind="test"):
        import pandas as pd
        return pd.read_parquet(e2e["root"] / "outputs" / "predictions" / f"fold_{fold}_{kind}_preds.parquet")

    def test_both_folds_ran_and_saved_predictions(self, e2e):
        assert [r["fold_idx"] for r in e2e["results"]] == [0, 1]
        for fold in (0, 1):
            preds = self._preds(e2e, fold)
            assert len(preds) == 40 and preds["rv_pred"].notna().all()     # 20 days x 2 symbols

    def test_forecast_is_the_average_of_the_members(self, e2e):
        import numpy as np
        preds = self._preds(e2e, 0)
        assert {"rv_pred_seed1", "rv_pred_seed2"} <= set(preds.columns) and "rv_pred_seed3" not in preds.columns
        np.testing.assert_allclose(preds["rv_pred"], preds[["rv_pred_seed1", "rv_pred_seed2"]].mean(axis=1), atol=1e-5)
        assert not np.allclose(preds["rv_pred_seed1"], preds["rv_pred_seed2"])

    def test_regime_columns_are_the_known_regime(self, e2e):
        import numpy as np
        preds = self._preds(e2e, 0)
        p = preds[[f"p_regime_{k}" for k in range(6)]].to_numpy()
        assert (p.sum(axis=1) == 1).all() and (p.argmax(axis=1) == preds["target_regime"]).all()
        np.testing.assert_allclose(preds[[f"gate_{k}" for k in range(6)]].sum(axis=1), 1.0, atol=1e-5)

    def test_anchor_is_the_har_iv_baseline_at_the_qlike_level(self, e2e):
        import numpy as np
        merged = self._preds(e2e, 0).merge(self._preds(e2e, 0, "baseline"), on=["date", "symbol"])
        assert {"persistence", "har_rv", "har_rv_adj", "har_rv_pooled", "har_iv", "har_iv_adj"} <= set(merged.columns)
        np.testing.assert_allclose(merged["rv_anchor"], merged["har_iv_adj"], atol=1e-4)
        assert (merged["har_iv_adj"] > merged["har_iv"]).all()

    def test_anchor_and_scaler_come_from_the_training_split_only(self, e2e):
        import numpy as np
        import torch
        from volregime.baselines.har_rv import HAR_IV_TIERS, TieredOLS
        spec = e2e["specs"][0]
        train = e2e["dataset"].get_subset(spec.train_start, spec.train_end)
        state = torch.load(e2e["root"] / "outputs" / "checkpoints" / "fold_0" / "best.pt",
                           map_location="cpu", weights_only=False)["model_state_dict"]
        ols = TieredOLS(HAR_IV_TIERS).fit(train.arrays("anchors"), train.arrays("targets")[:, 0])
        np.testing.assert_allclose(state["anchor.weights"].numpy(), ols.weights, atol=1e-5)
        assert bool(state["anchor.fitted"]) and bool(state["input_scaler.fitted"])
        vix = np.log(train.arrays("market_state")[:, 0])
        assert float(state["input_scaler.market_state_mean"][0]) == pytest.approx(vix.mean(), abs=1e-4)

    def test_one_checkpoint_per_member(self, e2e):
        for fold in (0, 1):
            folder = e2e["root"] / "outputs" / "checkpoints" / f"fold_{fold}"
            assert sorted(p.name for p in folder.glob("*.pt")) == ["best.pt", "best_seed2.pt"]

    def test_second_fold_is_warm_started(self, e2e):
        first, second = e2e["results"]
        assert [m["warm_started"] for m in first["members"]] == [False, False]
        assert [m["warm_started"] for m in second["members"]] == [True, True]
        assert all(m["epochs_run"] <= 1 for m in second["members"])     # warm_start.num_epochs
        assert [m["seed"] for m in second["members"]] == [1, 2]

    def test_a_resumed_fold_reads_the_previous_checkpoints(self, e2e):
        from volregime.training.walk_forward import WalkForwardOrchestrator as Orchestrator
        cfg = {"seed": 7, "model": E2E_MODEL, "training": E2E_TRAINING, "data": {"targets": {"forward_horizon": 21}}}
        resumed = Orchestrator(cfg, e2e["dataset"], output_dir=str(e2e["root"])).run(start_fold=1)
        assert [m["warm_started"] for m in resumed[0]["members"]] == [True, True]

    def test_saved_predictions_lists_the_folds_already_run(self, e2e):
        cfg = {"seed": 7, "model": E2E_MODEL, "training": E2E_TRAINING, "data": {"targets": {"forward_horizon": 21}}}
        orchestrator = WalkForwardOrchestrator(cfg, e2e["dataset"], output_dir=str(e2e["root"]))
        assert [p.name for p in orchestrator.saved_predictions()] == ["fold_0_test_preds.parquet", "fold_1_test_preds.parquet"]
        assert [p.name for p in orchestrator.saved_predictions(start_fold=1)] == ["fold_1_test_preds.parquet"]
        assert [p.name for p in orchestrator.saved_predictions(start_fold=0, end_fold=1)] == ["fold_0_test_preds.parquet"]

    def test_saved_predictions_is_empty_for_folds_not_run_yet(self, e2e):
        import copy
        training = copy.deepcopy(E2E_TRAINING)
        training["walk_forward"]["num_folds"] = 3                       # one more fold than the run trained
        cfg = {"seed": 7, "model": E2E_MODEL, "training": training, "data": {"targets": {"forward_horizon": 21}}}
        orchestrator = WalkForwardOrchestrator(cfg, e2e["dataset"], output_dir=str(e2e["root"]))
        assert len(orchestrator.compute_fold_specs()) == 3
        assert orchestrator.saved_predictions(start_fold=2) == []

    def test_fold_boundaries_respect_the_gaps(self, e2e):
        dates = e2e["dataset"].get_dates()
        for spec in e2e["specs"]:
            assert dates.index(spec.val_start) - dates.index(spec.train_end) == 6
            assert dates.index(spec.test_start) - dates.index(spec.val_end) == 6

    def test_fold_ensemble_reproduces_the_saved_forecast(self, e2e):
        import numpy as np
        import torch
        from volregime.training.ensemble import FoldEnsemble
        cfg = {"seed": 7, "model": E2E_MODEL, "training": E2E_TRAINING}
        ensemble = FoldEnsemble(cfg, fold_idx=0, output_dir=str(e2e["root"]))
        ensemble.load_members()
        assert len(ensemble.members) == 2
        spec = e2e["specs"][0]
        test = e2e["dataset"].get_subset(spec.test_start, spec.test_end)
        out = ensemble.predict(*[torch.from_numpy(test.arrays(n)) for n in ("surface", "returns", "vol_history", "market_state")],
                               anchors=torch.from_numpy(test.arrays("anchors")),
                               regime=torch.from_numpy(test.arrays("targets")[:, 2].astype("int64")))
        saved = self._preds(e2e, 0)
        np.testing.assert_allclose(out["rv_forecast"].cpu().numpy(), saved["rv_pred"], atol=1e-4)
        np.testing.assert_allclose(out["rv_forecast_std"].cpu().numpy(), saved["rv_pred_std"], atol=1e-4)


class TestDeepTsBaselineBudget:
    """The LSTM baseline has its own training budget and starts at the training mean."""

    def _orchestrator(self, tmp_path, **deep_ts):
        cfg = {"training": {
            # the main model's settings, which the baseline must not pick up
            "batch_size": 512, "num_epochs": 30,
            "optimizer": {"learning_rate": 1e-4, "weight_decay": 0.03},
            "early_stopping": {"patience": 5},
            "baselines": {"deep_ts_training": deep_ts} if deep_ts else {},
        }}
        return WalkForwardOrchestrator(cfg, _mock_dataset()[0], output_dir=str(tmp_path))

    def test_settings_come_from_the_baseline_block(self, tmp_path):
        s = self._orchestrator(tmp_path, learning_rate=5e-4, num_epochs=7, patience=2,
                               batch_size=32)._deep_ts_settings()
        assert (s["learning_rate"], s["num_epochs"], s["patience"], s["batch_size"]) == (5e-4, 7, 2, 32)

    def test_defaults_do_not_follow_the_model(self, tmp_path):
        s = self._orchestrator(tmp_path)._deep_ts_settings()
        assert s == {"learning_rate": 3e-4, "weight_decay": 0.01, "batch_size": 256,
                     "num_epochs": 100, "patience": 10, "min_delta": 1e-4}

    def test_output_starts_at_the_training_mean(self, tmp_path):
        import torch
        from volregime.baselines.deep_ts import LSTMBaseline
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.01, size=(50, 12, 4)).astype(np.float32)
        y = rng.normal(-2.65, 0.3, size=50).astype(np.float32)
        model = LSTMBaseline(input_dim=4)
        self._orchestrator(tmp_path, num_epochs=0)._train_deep_ts(
            model, "deep_ts_lstm", x, y, 0, torch.device("cpu"))
        assert model.head.bias.item() == pytest.approx(float(y[:40].mean()), abs=1e-5)   # first 80% = its training part

    def test_a_stale_checkpoint_is_not_reloaded(self, tmp_path):
        import torch
        from volregime.baselines.deep_ts import LSTMBaseline
        orchestrator = self._orchestrator(tmp_path, num_epochs=0)
        stale = tmp_path / "outputs" / "checkpoints" / "baselines" / "fold_0" / "deep_ts_lstm" / "best.pt"
        stale.parent.mkdir(parents=True)
        old = LSTMBaseline(input_dim=4)
        with torch.no_grad():
            old.head.bias.fill_(123.0)
        torch.save({"model_state_dict": old.state_dict()}, stale)
        model = LSTMBaseline(input_dim=4)
        x, y = np.zeros((20, 12, 4), np.float32), np.full(20, -3.0, np.float32)
        orchestrator._train_deep_ts(model, "deep_ts_lstm", x, y, 0, torch.device("cpu"))
        assert model.head.bias.item() == pytest.approx(-3.0)
