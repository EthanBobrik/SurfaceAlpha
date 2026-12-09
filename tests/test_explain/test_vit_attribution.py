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
        # experts start at zero by default, which makes every gradient of an untrained model zero
        "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1, "zero_init": False},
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
    def test_the_largest_cell_is_one_and_ratios_are_kept(self):
        """Scaling by the maximum only: a cell with a fifth of the top saliency reads 0.2, not 0."""
        n = _normalize(np.array([[1.0, 3.0], [2.0, 5.0]]))
        assert np.allclose(n, [[0.2, 0.6], [0.4, 1.0]])

    def test_an_all_zero_map_stays_zero(self):
        assert np.array_equal(_normalize(np.zeros((4, 5))), np.zeros((4, 5)))

    def test_constant_no_crash(self):
        assert np.all(np.isfinite(_normalize(np.ones((4, 5)))))


class TestToPatchGrid:
    def test_shape(self):
        assert _to_patch_grid(np.random.rand(12, 20)).shape == (N_PATCH_H, N_PATCH_W)

    def test_in_range(self):
        pg = _to_patch_grid(np.random.rand(12, 20))
        assert pg.min() >= 0.0 and pg.max() <= 1.0 + 1e-6

    def test_a_patch_with_half_the_top_saliency_reads_a_half(self):
        heatmap = np.full((12, 20), 0.25)
        heatmap[0:3, 0:4] = 1.0                       # the top patch
        heatmap[3:6, 4:8] = 0.5
        grid = _to_patch_grid(heatmap)
        assert grid[0, 0] == pytest.approx(1.0) and grid[1, 1] == pytest.approx(0.5)
        assert grid[3, 4] == pytest.approx(0.25)      # the weakest patch is not pushed to zero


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
    @pytest.mark.parametrize("output", ["rv_forecast", "rv_residual", "tail_prob"])
    def test_result_type(self, model, inputs, output):
        result = gradient_saliency(model, **inputs, output=output)
        assert isinstance(result, SurfaceAttributionResult)
        assert result.method == "gradient"

    def test_regime_outputs_are_gone(self, model, inputs):
        # the regime is an input from V6: there is nothing to attribute
        with pytest.raises(ValueError, match="regime is an input"):
            gradient_saliency(model, **inputs, output="regime_3")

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


class TestV6Inputs:
    """The regime routes the experts and an ensemble is explained as one model."""

    def _second_model(self):
        torch.manual_seed(5)
        return SurfaceAlphaModel(TINY_CFG).eval()

    def test_the_regime_changes_the_saliency(self, model, inputs):
        quiet = gradient_saliency(model, **inputs, output="rv_residual", regime=torch.tensor([0, 0]))
        stressed = gradient_saliency(model, **inputs, output="rv_residual", regime=torch.tensor([3, 3]))
        assert not np.allclose(quiet.channel_saliency, stressed.channel_saliency)

    def test_no_regime_is_not_the_same_as_a_regime(self, model, inputs):
        equal_weights = gradient_saliency(model, **inputs, output="rv_residual")
        routed = gradient_saliency(model, **inputs, output="rv_residual", regime=torch.tensor([0, 0]))
        assert not np.allclose(equal_weights.channel_saliency, routed.channel_saliency)

    def test_the_anchor_does_not_depend_on_the_surface(self, model, inputs):
        regime = torch.tensor([1, 4])
        without = gradient_saliency(model, **inputs, output="rv_forecast", regime=regime)
        with_anchor = gradient_saliency(model, **inputs, output="rv_forecast", regime=regime, anchors=torch.randn(B, 8))
        assert np.allclose(without.channel_saliency, with_anchor.channel_saliency)

    def test_saliency_of_an_ensemble_is_the_mean_of_the_members(self, model, inputs):
        from volregime.training.ensemble import MeanEnsemble
        other = self._second_model()
        regime = torch.tensor([2, 5])
        together = gradient_saliency(MeanEnsemble([model, other]), **inputs, output="rv_residual", regime=regime)
        parts = [gradient_saliency(m, **inputs, output="rv_residual", regime=regime).channel_saliency
                 for m in (model, other)]
        assert np.allclose(together.channel_saliency, (parts[0] + parts[1]) / 2, atol=1e-6)

    def test_rollout_of_an_ensemble_is_the_mean_of_the_members(self, model, inputs):
        from volregime.training.ensemble import MeanEnsemble
        from volregime.explain.vit_attribution import rollout_patch_scores
        other = self._second_model()
        together = rollout_patch_scores(MeanEnsemble([model, other]), inputs["surface"])
        parts = [rollout_patch_scores(m, inputs["surface"]) for m in (model, other)]
        assert together.shape == (B, N_PATCHES)
        assert np.allclose(together, (parts[0] + parts[1]) / 2, atol=1e-6)

    def test_rollout_accepts_an_ensemble(self, model, inputs):
        from volregime.training.ensemble import MeanEnsemble
        result = attention_rollout(MeanEnsemble([model, self._second_model()]), **inputs)
        assert result.heatmap.shape == (GRID_H, GRID_W) and result.method == "attention_rollout"


class TestRolloutSeesStandardisedSurfaces:
    """The model standardises its inputs first, so the rollout has to do the same."""

    def _fitted_model(self):
        torch.manual_seed(7)
        m = SurfaceAlphaModel(TINY_CFG).eval()
        rng = np.random.default_rng(0)
        surfaces = rng.normal(loc=5.0, scale=3.0, size=(50, 6, 12, 20)).astype(np.float32)
        m.input_scaler.fit(surfaces, rng.normal(size=(50, 60, 8)).astype(np.float32),
                           rng.normal(size=(50, 11)).astype(np.float32), rng.normal(size=(50, 3)).astype(np.float32))
        return m

    def test_scores_use_the_scaled_surface(self):
        from volregime.explain.vit_attribution import rollout_patch_scores
        m = self._fitted_model()
        torch.manual_seed(8)
        raw = torch.randn(B, 6, 12, 20) * 3.0 + 5.0
        scaled = m.input_scaler(raw, torch.zeros(B, 60, 8), torch.zeros(B, 11), torch.zeros(B, 3))[0]
        tokens = _embed_surface_tokens(m.surface_encoder, scaled)
        expected = _compute_rollout(_forward_transformer_with_attn(m.surface_encoder.transformer, tokens), 0.1)[:, 0, 1:]
        assert np.allclose(rollout_patch_scores(m, raw), expected.numpy(), atol=1e-6)

    def test_scaling_matters_here(self):
        """Guard for the test above: on this model the raw surface gives different scores."""
        m = self._fitted_model()
        torch.manual_seed(8)
        raw = torch.randn(B, 6, 12, 20) * 3.0 + 5.0
        scaled = m.input_scaler(raw, torch.zeros(B, 60, 8), torch.zeros(B, 11), torch.zeros(B, 3))[0]
        assert not torch.allclose(raw, scaled)
