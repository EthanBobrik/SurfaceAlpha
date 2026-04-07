"""Tests for explain/vit_attribution.py."""

import numpy as np
import pytest
import torch

from volregime.models.full_model import SurfaceAlphaModel
from volregime.explain.vit_attribution import (
    GRID_H, GRID_W, N_PATCH_H, N_PATCH_W, N_PATCHES, PATCH_H, PATCH_W,
    SURFACE_CHANNELS, SurfaceAttributionResult,
    _compute_rollout, _embed_surface_tokens, _forward_transformer_with_attn,
    _normalize, _to_patch_grid, _upsample_patch_to_surface,
    attention_rollout, gradient_saliency,
)

TINY_CFG = {
    "model": {
        "surface_encoder": {
            "num_input_channels": 6, "patch_size_h": 3, "patch_size_w": 4,
            "embed_dim": 16, "num_heads": 2, "num_layers": 2,
            "mlp_ratio": 2.0, "dropout": 0.0,
        },
        "returns_encoder": {
            "backbone": "gru", "input_dim": 8, "hidden_dim": 16,
            "num_layers": 1, "dropout": 0.0,
        },
        "context_encoder": {"input_dim": 14, "hidden_dims": [16, 8], "dropout": 0.0},
        "fusion":          {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
        "output_heads": {
            "vol_head":    {"hidden_dim": 16, "num_layers": 1},
            "tail_head":   {"hidden_dim": 16, "num_layers": 1},
            "regime_head": {"num_regimes": 6, "hidden_dim": 16, "num_layers": 1},
        },
        "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1},
    }
}

B = 2


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = SurfaceAlphaModel(TINY_CFG)
    m.eval()
    return m


@pytest.fixture(scope="module")
def inputs():
    torch.manual_seed(1)
    return {
        "surface":      torch.randn(B, 6, 12, 20),
        "returns":      torch.randn(B, 60, 8),
        "vol_history":  torch.randn(B, 11),
        "market_state": torch.randn(B, 3),
    }


class TestConstants:
    def test_surface_channels_count(self):
        assert len(SURFACE_CHANNELS) == 6

    def test_patch_grid_dimensions(self):
        assert GRID_H // PATCH_H == N_PATCH_H == 4
        assert GRID_W // PATCH_W == N_PATCH_W == 5
        assert N_PATCHES == 20


class TestNormalise:
    def test_min_zero_max_one(self):
        n = _normalize(np.array([[1.0, 3.0], [2.0, 5.0]]))
        assert np.isclose(n.min(), 0.0) and np.isclose(n.max(), 1.0)

    def test_constant_no_crash(self):
        assert np.all(np.isfinite(_normalize(np.ones((4, 5)))))


class TestToPatchGrid:
    def test_shape(self):
        assert _to_patch_grid(np.random.rand(12, 20)).shape == (N_PATCH_H, N_PATCH_W)

    def test_in_range(self):
        pg = _to_patch_grid(np.random.rand(12, 20))
        assert pg.min() >= 0.0 and pg.max() <= 1.0 + 1e-6


class TestUpsamplePatchToSurface:
    def test_output_shape(self):
        assert _upsample_patch_to_surface(np.random.rand(N_PATCH_H, N_PATCH_W)).shape == (GRID_H, GRID_W)

    def test_constant_patch_uniform(self):
        assert np.allclose(_upsample_patch_to_surface(np.ones((N_PATCH_H, N_PATCH_W))), 1.0)


class TestComputeRollout:
    def test_output_shape(self):
        seq  = N_PATCHES + 1
        attn = [torch.rand(B, seq, seq) for _ in range(3)]
        for a in attn:
            a /= a.sum(dim=-1, keepdim=True)
        assert _compute_rollout(attn, 0.0).shape == (B, seq, seq)

    def test_rows_sum_to_one(self):
        seq  = 4
        attn = [torch.rand(B, seq, seq) for _ in range(2)]
        for a in attn:
            a /= a.sum(dim=-1, keepdim=True)
        r = _compute_rollout(attn, 0.0)
        assert torch.allclose(r.sum(dim=-1), torch.ones(B, seq), atol=1e-5)


class TestEmbedSurfaceTokens:
    def test_shape(self, model, inputs):
        D = TINY_CFG["model"]["surface_encoder"]["embed_dim"]
        with torch.no_grad():
            tokens = _embed_surface_tokens(model.surface_encoder, inputs["surface"])
        assert tokens.shape == (B, N_PATCHES + 1, D)


class TestForwardTransformerWithAttn:
    def test_num_weight_matrices(self, model, inputs):
        n_layers = TINY_CFG["model"]["surface_encoder"]["num_layers"]
        with torch.no_grad():
            tokens = _embed_surface_tokens(model.surface_encoder, inputs["surface"])
            ws = _forward_transformer_with_attn(model.surface_encoder.transformer, tokens)
        assert len(ws) == n_layers

    def test_attn_weight_shapes(self, model, inputs):
        seq = N_PATCHES + 1
        with torch.no_grad():
            tokens = _embed_surface_tokens(model.surface_encoder, inputs["surface"])
            ws = _forward_transformer_with_attn(model.surface_encoder.transformer, tokens)
        for w in ws:
            assert w.shape == (B, seq, seq)

    def test_rows_sum_to_one(self, model, inputs):
        with torch.no_grad():
            tokens = _embed_surface_tokens(model.surface_encoder, inputs["surface"])
            ws = _forward_transformer_with_attn(model.surface_encoder.transformer, tokens)
        for w in ws:
            assert torch.allclose(w.sum(dim=-1), torch.ones(B, N_PATCHES + 1), atol=1e-5)


class TestGradientSaliency:
    @pytest.mark.parametrize("output", ["rv_forecast", "tail_prob", "regime_3"])
    def test_result_type(self, model, inputs, output):
        result = gradient_saliency(model, **inputs, output=output)
        assert isinstance(result, SurfaceAttributionResult)
        assert result.method == "gradient"

    def test_heatmap_shape(self, model, inputs):
        assert gradient_saliency(model, **inputs).heatmap.shape == (GRID_H, GRID_W)

    def test_heatmap_in_range(self, model, inputs):
        h = gradient_saliency(model, **inputs).heatmap
        assert h.min() >= -1e-6 and h.max() <= 1.0 + 1e-6

    def test_patch_importance_shape(self, model, inputs):
        assert gradient_saliency(model, **inputs).patch_importance.shape == (N_PATCH_H, N_PATCH_W)

    def test_channel_saliency_shape(self, model, inputs):
        assert gradient_saliency(model, **inputs).channel_saliency.shape == (6, GRID_H, GRID_W)

    def test_not_all_zero(self, model, inputs):
        assert gradient_saliency(model, **inputs).heatmap.max() > 0.0

    def test_aggregate_max(self, model, inputs):
        assert gradient_saliency(model, **inputs, aggregate="max").heatmap.shape == (GRID_H, GRID_W)

    def test_invalid_output_raises(self, model, inputs):
        with pytest.raises(ValueError, match="Unknown output"):
            gradient_saliency(model, **inputs, output="bad_key")


class TestAttentionRollout:
    def test_result_type(self, model, inputs):
        assert isinstance(attention_rollout(model, **inputs), SurfaceAttributionResult)

    def test_heatmap_shape(self, model, inputs):
        assert attention_rollout(model, **inputs).heatmap.shape == (GRID_H, GRID_W)

    def test_heatmap_in_range(self, model, inputs):
        h = attention_rollout(model, **inputs).heatmap
        assert h.min() >= -1e-6 and h.max() <= 1.0 + 1e-6

    def test_patch_importance_shape(self, model, inputs):
        assert attention_rollout(model, **inputs).patch_importance.shape == (N_PATCH_H, N_PATCH_W)

    def test_no_channel_saliency(self, model, inputs):
        assert attention_rollout(model, **inputs).channel_saliency is None

    def test_no_hooks_remain_after_call(self, model, inputs):
        before = sum(len(l.self_attn._forward_hooks)
                     for l in model.surface_encoder.transformer.layers)
        attention_rollout(model, **inputs)
        after = sum(len(l.self_attn._forward_hooks)
                    for l in model.surface_encoder.transformer.layers)
        assert after == before
