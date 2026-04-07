"""Tests for explain/shap_tabular.py."""

import numpy as np
import pytest
import torch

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
def baselines():
    return {
        "surface": torch.zeros(1, 6, 12, 20),
        "returns": torch.zeros(1, 60, 8),
    }


class TestConstants:
    def test_feature_names_count(self):
        from volregime.explain.shap_tabular import DEFAULT_FEATURE_NAMES
        assert len(DEFAULT_FEATURE_NAMES) == 14

    def test_vol_history_dim(self):
        from volregime.explain.shap_tabular import VOL_HISTORY_DIM
        assert VOL_HISTORY_DIM == 11

    def test_market_state_dim(self):
        from volregime.explain.shap_tabular import MARKET_STATE_DIM
        assert MARKET_STATE_DIM == 3

    def test_feature_names_includes_iv_rank(self):
        from volregime.explain.shap_tabular import DEFAULT_FEATURE_NAMES
        assert "iv_rank" in DEFAULT_FEATURE_NAMES

    def test_feature_names_includes_vix(self):
        from volregime.explain.shap_tabular import DEFAULT_FEATURE_NAMES
        assert "vix" in DEFAULT_FEATURE_NAMES


class TestShapResult:
    def test_fields_accessible(self):
        from volregime.explain.shap_tabular import ShapResult, DEFAULT_FEATURE_NAMES
        r = ShapResult(
            shap_values=np.zeros((5, 14)),
            base_values=np.zeros(5),
            data=np.zeros((5, 14)),
            feature_names=DEFAULT_FEATURE_NAMES,
            output_name="rv_forecast",
        )
        assert r.shap_values.shape == (5, 14)
        assert r.base_values.shape == (5,)
        assert r.data.shape == (5, 14)
        assert r.output_name == "rv_forecast"
        assert r.feature_names == DEFAULT_FEATURE_NAMES

    def test_custom_output_name(self):
        from volregime.explain.shap_tabular import ShapResult
        r = ShapResult(
            shap_values=np.zeros((2, 14)),
            base_values=np.zeros(2),
            data=np.zeros((2, 14)),
            feature_names=[f"f{i}" for i in range(14)],
            output_name="regime_2",
        )
        assert r.output_name == "regime_2"


class TestContextWrapper:
    def test_rv_forecast_output_shape(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="rv_forecast",
        )
        wrapper.eval()
        context = torch.rand(5, 14)
        out = wrapper(context)
        assert out.shape == (5,)

    def test_regime_output_shape(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        for k in range(6):
            wrapper = _ContextWrapper(
                tiny_model,
                baselines["surface"],
                baselines["returns"],
                output=f"regime_{k}",
            )
            wrapper.eval()
            context = torch.rand(4, 14)
            out = wrapper(context)
            assert out.shape == (4,), f"regime_{k} output shape mismatch"

    def test_regime_probs_in_zero_one(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="regime_0",
        )
        wrapper.eval()
        context = torch.rand(8, 14)
        with torch.no_grad():
            out = wrapper(context)
        assert (out >= 0).all() and (out <= 1).all()

    def test_rv_forecast_positive(self, tiny_model, baselines):
        """rv_forecast should be non-negative (it's a variance/vol estimate)."""
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="rv_forecast",
        )
        wrapper.eval()
        context = torch.rand(6, 14)
        with torch.no_grad():
            out = wrapper(context)
        assert (out >= 0).all()

    def test_invalid_output_raises(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="invalid_output",
        )
        wrapper.eval()
        with pytest.raises(ValueError, match="Unknown output target"):
            wrapper(torch.rand(2, 14))

    def test_tail_prob_bug_fixed(self, tiny_model, baselines):
        """Verify that 'tail_prob' (no space) now works correctly."""
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="tail_prob",
        )
        wrapper.eval()
        context = torch.rand(2, 14)
        out = wrapper(context)
        assert out.shape == (2,)

    def test_surface_baseline_broadcast(self, tiny_model, baselines):
        """Wrapper must correctly broadcast the (1, ...) baseline to batch size B."""
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],   # (1, 6, 12, 20)
            baselines["returns"],   # (1, 60, 8)
            output="rv_forecast",
        )
        wrapper.eval()
        B = 7
        context = torch.rand(B, 14)
        with torch.no_grad():
            out = wrapper(context)
        assert out.shape == (B,)

    def test_vol_history_split(self, tiny_model, baselines):
        """Verify that vol_history_dim=11 correctly splits the 14-dim context."""
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="rv_forecast",
            vol_history_dim=11,
        )
        wrapper.eval()
        context = torch.rand(3, 14)
        with torch.no_grad():
            out = wrapper(context)
        assert out.shape == (3,)

    def test_buffers_registered(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="rv_forecast",
        )
        buffer_names = [n for n, _ in wrapper.named_buffers()]
        assert "surface_baseline" in buffer_names
        assert "returns_baseline" in buffer_names

    def test_no_grad_needed_for_forward(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="regime_3",
        )
        wrapper.eval()
        context = torch.rand(3, 14)
        with torch.no_grad():
            out = wrapper(context)
        assert out.shape == (3,)


shap = pytest.importorskip("shap", reason="shap package not installed")


class TestSHAPExplainerBugs:
    def test_init_no_longer_raises(self, tiny_model, baselines):
        from volregime.explain.shap_tabular import SHAPExplainer
        background = np.random.randn(10, 14).astype(np.float32)
        SHAPExplainer(
            model=tiny_model,
            background=background,
            surface_baseline=baselines["surface"],
            returns_baseline=baselines["returns"],
            device=torch.device("cpu"),
            output="rv_forecast",
        )

    def test_mean_absolute_importance_works(self, tiny_model, baselines):
        """Verify that mean_absolute_importance correctly calls .tolist()."""
        from volregime.explain.shap_tabular import ShapResult, SHAPExplainer, DEFAULT_FEATURE_NAMES
        from volregime.explain.shap_tabular import _ContextWrapper
        wrapper = _ContextWrapper(
            tiny_model,
            baselines["surface"],
            baselines["returns"],
            output="rv_forecast",
        )
        explainer = object.__new__(SHAPExplainer)
        explainer.feature_names = DEFAULT_FEATURE_NAMES
        explainer.output = "rv_forecast"
        explainer.device = torch.device("cpu")
        result = ShapResult(
            shap_values=np.random.randn(5, 14).astype(np.float32),
            base_values=np.zeros(5, dtype=np.float32),
            data=np.random.randn(5, 14).astype(np.float32),
            feature_names=DEFAULT_FEATURE_NAMES,
            output_name="rv_forecast",
        )
        importance = explainer.mean_absolute_importance(result)
        assert len(importance) == 14
        assert isinstance(importance, dict)


class TestToShapExplanation:
    def test_to_shap_explanation_returns_explanation(self, tiny_model, baselines):
        """to_shap_explanation wraps a ShapResult into shap.Explanation."""
        from volregime.explain.shap_tabular import (
            ShapResult,
            SHAPExplainer,
            DEFAULT_FEATURE_NAMES,
            _ContextWrapper,
        )
        N = 5
        result = ShapResult(
            shap_values=np.random.randn(N, 14).astype(np.float32),
            base_values=np.full(N, 0.1, dtype=np.float32),
            data=np.random.randn(N, 14).astype(np.float32),
            feature_names=DEFAULT_FEATURE_NAMES,
            output_name="rv_forecast",
        )
        explainer = object.__new__(SHAPExplainer)
        explanation = explainer.to_shap_explanation(result)
        assert isinstance(explanation, shap.Explanation)
        assert explanation.values.shape == (N, 14)
        assert list(explanation.feature_names) == DEFAULT_FEATURE_NAMES
