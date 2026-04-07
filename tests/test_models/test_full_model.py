"""Tests for models/full_model.py — SurfaceAlphaModel end-to-end."""

import torch
import pytest
from volregime.models.full_model import SurfaceAlphaModel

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

B = 4


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = SurfaceAlphaModel(TINY_CFG)
    m.eval()
    return m


@pytest.fixture(scope="module")
def inputs():
    torch.manual_seed(1)
    return (
        torch.randn(B, 6, 12, 20),
        torch.randn(B, 60, 8),
        torch.randn(B, 11),
        torch.randn(B, 3),
    )


class TestOutputs:
    def test_output_keys(self, model, inputs):
        assert set(model(*inputs)) == {
            "rv_forecast", "tail_prob", "regime_logits", "regime_probs", "expert_preds"
        }

    def test_rv_forecast_shape(self, model, inputs):
        assert model(*inputs)["rv_forecast"].shape == (B,)

    def test_tail_prob_shape_and_range(self, model, inputs):
        tp = model(*inputs)["tail_prob"]
        assert tp.shape == (B,)
        assert tp.min().item() >= 0.0 and tp.max().item() <= 1.0

    def test_regime_logits_shape(self, model, inputs):
        assert model(*inputs)["regime_logits"].shape == (B, 6)

    def test_regime_probs_sum_to_one(self, model, inputs):
        probs = model(*inputs)["regime_probs"]
        assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-5)

    def test_expert_preds_shape(self, model, inputs):
        assert model(*inputs)["expert_preds"].shape == (B, 6)

    def test_rv_equals_weighted_expert_sum(self, model, inputs):
        out = model(*inputs)
        expected = (out["regime_probs"] * out["expert_preds"]).sum(dim=1)
        assert torch.allclose(out["rv_forecast"], expected, atol=1e-5)


class TestGradients:
    def test_grad_flows_to_surface(self, model):
        surf = torch.randn(B, 6, 12, 20, requires_grad=True)
        model(surf, torch.randn(B, 60, 8), torch.randn(B, 11), torch.randn(B, 3))[
            "rv_forecast"
        ].sum().backward()
        assert surf.grad is not None

    def test_grad_flows_to_returns(self, model):
        ret = torch.randn(B, 60, 8, requires_grad=True)
        model(torch.randn(B, 6, 12, 20), ret, torch.randn(B, 11), torch.randn(B, 3))[
            "rv_forecast"
        ].sum().backward()
        assert ret.grad is not None

    def test_grad_flows_to_vol_history(self, model):
        vh = torch.randn(B, 11, requires_grad=True)
        model(torch.randn(B, 6, 12, 20), torch.randn(B, 60, 8), vh, torch.randn(B, 3))[
            "rv_forecast"
        ].sum().backward()
        assert vh.grad is not None


class TestMisc:
    def test_nan_vol_history_no_nan_output(self, model):
        out = model(
            torch.randn(B, 6, 12, 20),
            torch.randn(B, 60, 8),
            torch.full((B, 11), float("nan")),
            torch.randn(B, 3),
        )
        assert not torch.isnan(out["rv_forecast"]).any()

    def test_count_parameters_keys(self, model):
        counts = model.count_parameters()
        expected = {"surface_encoder", "returns_encoder", "context_encoder",
                    "fusion", "vol_head", "tail_head", "regime_head", "regime_moe", "total"}
        assert set(counts) == expected

    def test_total_equals_sum_of_parts(self, model):
        counts = model.count_parameters()
        assert counts["total"] == sum(v for k, v in counts.items() if k != "total")

    def test_eval_deterministic(self, model, inputs):
        with torch.no_grad():
            o1 = model(*inputs)
            o2 = model(*inputs)
        assert torch.allclose(o1["rv_forecast"], o2["rv_forecast"])
