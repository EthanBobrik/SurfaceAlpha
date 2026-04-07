"""Tests for explain/regime_importance.py."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from volregime.explain.regime_importance import (
    DEFAULT_FEATURE_NAMES,
    REGIME_NAMES,
    RegimeImportance,
    RegimeImportanceResult,
    VOL_HISTORY_DIM,
    gradient_x_input_regime,
)

TINY_CFG = {
    "model": {
        "surface_encoder": {
            "in_channels": 6,
            "patch_rows": 4,
            "patch_cols": 4,
            "embed_dim": 16,
            "num_heads": 2,
            "num_layers": 1,
            "mlp_ratio": 2.0,
            "dropout": 0.0,
            "n_maturity": 12,
            "n_moneyness": 20,
        },
        "returns_encoder": {
            "type": "gru",
            "input_dim": 8,
            "hidden_dim": 16,
            "num_layers": 1,
            "dropout": 0.0,
            "lookback": 60,
        },
        "context_encoder": {
            "input_dim": 14,
            "hidden_dims": [16],
            "dropout": 0.0,
        },
        "fusion": {
            "type": "concat",
            "output_dim": 16,
            "dropout": 0.0,
        },
        "regime_moe": {
            "num_experts": 6,
            "hidden_dim": 16,
            "output_dim": 1,
            "dropout": 0.0,
        },
        "output_heads": {
            "vol_hidden": 16,
            "tail_hidden": 16,
            "regime_hidden": 16,
            "num_regimes": 6,
        },
    }
}


@pytest.fixture(scope="module")
def tiny_model():
    from volregime.models.full_model import SurfaceAlphaModel
    model = SurfaceAlphaModel(TINY_CFG)
    model.eval()
    return model


@pytest.fixture()
def batch_tensors():
    B = 4
    rng = torch.manual_seed(42)
    return {
        "surface": torch.randn(B, 6, 12, 20),
        "returns": torch.randn(B, 60, 8),
        "vol_history": torch.rand(B, 11),
        "market_state": torch.rand(B, 3),
        "target_rv": torch.rand(B),
        "target_tail": torch.randint(0, 2, (B,)),
        "target_regime": torch.randint(0, 6, (B,)),
    }


class TestConstants:
    def test_feature_names_count(self):
        assert len(DEFAULT_FEATURE_NAMES) == 14

    def test_vol_history_dim(self):
        assert VOL_HISTORY_DIM == 11

    def test_regime_names_count(self):
        assert len(REGIME_NAMES) == 6

    def test_regime_names_content(self):
        assert "bull_quiet" in REGIME_NAMES
        assert "bear_volatile" in REGIME_NAMES
        assert "sideways_quiet" in REGIME_NAMES


class TestGradientXInputRegime:
    def test_output_shape(self, tiny_model, batch_tensors):
        device = torch.device("cpu")
        result = gradient_x_input_regime(
            tiny_model,
            batch_tensors["vol_history"],
            batch_tensors["market_state"],
            batch_tensors["surface"],
            batch_tensors["returns"],
            device,
        )
        B = batch_tensors["surface"].shape[0]
        assert result.shape == (B, 6, 14)

    def test_returns_numpy(self, tiny_model, batch_tensors):
        device = torch.device("cpu")
        result = gradient_x_input_regime(
            tiny_model,
            batch_tensors["vol_history"],
            batch_tensors["market_state"],
            batch_tensors["surface"],
            batch_tensors["returns"],
            device,
        )
        assert isinstance(result, np.ndarray)

    def test_nonzero_attributions(self, tiny_model, batch_tensors):
        """At least some attributions should be non-zero."""
        device = torch.device("cpu")
        result = gradient_x_input_regime(
            tiny_model,
            batch_tensors["vol_history"],
            batch_tensors["market_state"],
            batch_tensors["surface"],
            batch_tensors["returns"],
            device,
        )
        assert np.abs(result).sum() > 0

    def test_single_sample(self, tiny_model):
        device = torch.device("cpu")
        result = gradient_x_input_regime(
            tiny_model,
            torch.rand(1, 11),
            torch.rand(1, 3),
            torch.randn(1, 6, 12, 20),
            torch.randn(1, 60, 8),
            device,
        )
        assert result.shape == (1, 6, 14)

    def test_float_dtype(self, tiny_model, batch_tensors):
        device = torch.device("cpu")
        result = gradient_x_input_regime(
            tiny_model,
            batch_tensors["vol_history"],
            batch_tensors["market_state"],
            batch_tensors["surface"],
            batch_tensors["returns"],
            device,
        )
        assert result.dtype == np.float32 or result.dtype == np.float64


class TestRegimeImportanceResult:
    @pytest.fixture()
    def dummy_result(self):
        mean_attr = np.abs(np.random.randn(6, 14))
        mean_feat = np.random.randn(6, 14)
        counts = np.array([10, 5, 8, 3, 12, 6])
        return RegimeImportanceResult(
            mean_attribution=mean_attr,
            mean_feature_by_regime=mean_feat,
            regime_counts=counts,
            feature_names=DEFAULT_FEATURE_NAMES,
        )

    def test_default_regime_names(self, dummy_result):
        assert dummy_result.regime_names == REGIME_NAMES

    def test_to_attribution_df_shape(self, dummy_result):
        df = dummy_result.to_attribution_df()
        assert df.shape == (6, 14)

    def test_to_attribution_df_index(self, dummy_result):
        df = dummy_result.to_attribution_df()
        assert list(df.index) == REGIME_NAMES

    def test_to_attribution_df_columns(self, dummy_result):
        df = dummy_result.to_attribution_df()
        assert list(df.columns) == DEFAULT_FEATURE_NAMES

    def test_to_feature_df_shape(self, dummy_result):
        df = dummy_result.to_feature_df()
        assert df.shape == (6, 14)

    def test_to_feature_df_index(self, dummy_result):
        df = dummy_result.to_feature_df()
        assert list(df.index) == REGIME_NAMES

    def test_top_features_per_regime_default_n(self, dummy_result):
        top = dummy_result.top_features_per_regime()
        assert set(top.keys()) == set(REGIME_NAMES)
        for regime in REGIME_NAMES:
            assert len(top[regime]) == 5

    def test_top_features_per_regime_custom_n(self, dummy_result):
        top = dummy_result.top_features_per_regime(n=3)
        for regime in REGIME_NAMES:
            assert len(top[regime]) == 3

    def test_top_features_are_feature_names(self, dummy_result):
        top = dummy_result.top_features_per_regime(n=5)
        for regime in REGIME_NAMES:
            for feat in top[regime]:
                assert feat in DEFAULT_FEATURE_NAMES

    def test_top_features_are_sorted(self, dummy_result):
        """Top features should be in descending importance order."""
        top_all = dummy_result.top_features_per_regime(n=14)
        for i, regime in enumerate(REGIME_NAMES):
            idxs = [DEFAULT_FEATURE_NAMES.index(f) for f in top_all[regime]]
            importances = [dummy_result.mean_attribution[i, idx] for idx in idxs]
            assert importances == sorted(importances, reverse=True)

    def test_custom_feature_names(self):
        custom_names = [f"feat_{i}" for i in range(14)]
        result = RegimeImportanceResult(
            mean_attribution=np.zeros((6, 14)),
            mean_feature_by_regime=np.zeros((6, 14)),
            regime_counts=np.zeros(6, dtype=int),
            feature_names=custom_names,
        )
        df = result.to_attribution_df()
        assert list(df.columns) == custom_names


def _make_loader(n_batches=2, batch_size=4):
    """Return a simple iterable of batch dicts."""
    batches = []
    for _ in range(n_batches):
        B = batch_size
        batches.append({
            "surface": torch.randn(B, 6, 12, 20),
            "returns": torch.randn(B, 60, 8),
            "vol_history": torch.rand(B, 11),
            "market_state": torch.rand(B, 3),
            "target_rv": torch.rand(B),
            "target_tail": torch.randint(0, 2, (B,)),
            "target_regime": torch.randint(0, 6, (B,)),
        })
    return batches


class TestRegimeImportance:
    def test_init_default_feature_names(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        assert ri.feature_names == DEFAULT_FEATURE_NAMES

    def test_init_custom_feature_names(self, tiny_model):
        custom = [f"f{i}" for i in range(14)]
        ri = RegimeImportance(tiny_model, torch.device("cpu"), feature_names=custom)
        assert ri.feature_names == custom

    def test_init_sets_eval_mode(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        assert not ri.model.training

    def test_attribution_for_batch_shape(self, tiny_model, batch_tensors):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        result = ri.attribution_for_batch(batch_tensors)
        B = batch_tensors["surface"].shape[0]
        assert result.shape == (B, 6, 14)

    def test_attribution_for_batch_numpy(self, tiny_model, batch_tensors):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        result = ri.attribution_for_batch(batch_tensors)
        assert isinstance(result, np.ndarray)

    def test_compute_returns_result(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=2, batch_size=4)
        result = ri.compute(loader)
        assert isinstance(result, RegimeImportanceResult)

    def test_compute_mean_attribution_shape(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=2, batch_size=4)
        result = ri.compute(loader)
        assert result.mean_attribution.shape == (6, 14)

    def test_compute_mean_feature_shape(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=2, batch_size=4)
        result = ri.compute(loader)
        assert result.mean_feature_by_regime.shape == (6, 14)

    def test_compute_counts_sum(self, tiny_model):
        n_batches, batch_size = 2, 4
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=n_batches, batch_size=batch_size)
        result = ri.compute(loader)
        assert result.regime_counts.sum() == n_batches * batch_size

    def test_compute_mean_attribution_nonnegative(self, tiny_model):
        """mean_attribution is mean of absolute values — must be >= 0."""
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=2, batch_size=4)
        result = ri.compute(loader)
        assert (result.mean_attribution >= 0).all()

    def test_compute_feature_names_preserved(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=1, batch_size=3)
        result = ri.compute(loader)
        assert result.feature_names == DEFAULT_FEATURE_NAMES

    def test_compute_regime_names_preserved(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=1, batch_size=3)
        result = ri.compute(loader)
        assert result.regime_names == REGIME_NAMES

    def test_compute_attribution_df_callable(self, tiny_model):
        ri = RegimeImportance(tiny_model, torch.device("cpu"))
        loader = _make_loader(n_batches=1, batch_size=4)
        result = ri.compute(loader)
        df = result.to_attribution_df()
        assert df.shape == (6, 14)
