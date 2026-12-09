"""Tests for models/full_model.py — SurfaceAlphaModel end-to-end."""

import numpy as np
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
            "rv_forecast", "rv_anchor", "rv_residual", "tail_prob",
            "gate_weights", "regime_probs", "expert_preds",
        }

    def test_rv_forecast_shape(self, model, inputs):
        assert model(*inputs)["rv_forecast"].shape == (B,)

    def test_tail_prob_shape_and_range(self, model, inputs):
        tp = model(*inputs)["tail_prob"]
        assert tp.shape == (B,)
        assert tp.min().item() >= 0.0 and tp.max().item() <= 1.0

    def test_gate_weights_sum_to_one(self, model, inputs):
        weights = model(*inputs, regime=torch.tensor([0, 1, 4, 5]))["gate_weights"]
        assert weights.shape == (B, 6)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(B), atol=1e-5)

    def test_expert_preds_shape(self, model, inputs):
        assert model(*inputs)["expert_preds"].shape == (B, 6)

    def test_rv_equals_weighted_expert_sum(self, model, inputs):
        out = model(*inputs, anchors=torch.randn(B, 8), regime=torch.tensor([0, 1, 4, 5]))
        expected = (out["gate_weights"] * out["expert_preds"]).sum(dim=1)
        assert torch.allclose(out["rv_forecast"], expected, atol=1e-5)

    def test_forecast_is_anchor_plus_residual(self, model, inputs):
        out = model(*inputs, anchors=torch.randn(B, 8), regime=torch.tensor([0, 1, 4, 5]))
        assert torch.allclose(out["rv_forecast"], out["rv_anchor"] + out["rv_residual"], atol=1e-6)


class TestAnchorAndRegime:
    """The network corrects a fixed forecast and is routed by the known regime."""

    @pytest.fixture()
    def fitted(self):
        torch.manual_seed(0)
        m = SurfaceAlphaModel(TINY_CFG).eval()
        rng = np.random.default_rng(0)
        anchors = rng.normal(size=(400, 8)).astype(np.float32)
        m.anchor.fit(anchors, (anchors[:, :5].sum(axis=1) - 3.0 + rng.normal(0, 0.2, 400)).astype(np.float32))
        return m

    def test_an_untrained_model_is_exactly_the_anchor(self, fitted, inputs):
        anchors = torch.randn(B, 8)
        out = fitted(*inputs, anchors=anchors, regime=torch.tensor([0, 1, 4, 5]))
        assert torch.equal(out["rv_forecast"], fitted.anchor(anchors))
        assert torch.equal(out["rv_residual"], torch.zeros(B))

    def test_one_training_step_moves_it_off_the_anchor(self, inputs):
        torch.manual_seed(0)
        m = SurfaceAlphaModel(TINY_CFG).train()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        (m(*inputs, regime=torch.tensor([0, 1, 4, 5]))["rv_forecast"] - 1.0).pow(2).mean().backward()
        opt.step()
        assert m.eval()(*inputs, regime=torch.tensor([0, 1, 4, 5]))["rv_residual"].abs().sum() > 0

    def test_without_anchors_the_forecast_is_the_residual(self, fitted, inputs):
        out = fitted(*inputs)
        assert torch.equal(out["rv_anchor"], torch.zeros(B))

    def test_missing_anchor_features_do_not_produce_nan(self, fitted, inputs):
        anchors = torch.randn(B, 8)
        anchors[0, 4] = float("nan")
        anchors[1] = float("nan")
        assert torch.isfinite(fitted(*inputs, anchors=anchors)["rv_forecast"]).all()

    def test_the_regime_sets_the_gate(self, model, inputs):
        weights = model(*inputs, regime=torch.tensor([0, 0, 3, 3]))["gate_weights"]
        assert torch.equal(weights[0], weights[1]) and torch.equal(weights[2], weights[3])
        assert weights[0].argmax() == 0 and weights[2].argmax() == 3

    def test_no_regime_weights_the_experts_equally(self, model, inputs):
        assert torch.allclose(model(*inputs)["gate_weights"], torch.full((B, 6), 1 / 6))

    def test_there_is_no_regime_head_left(self, model):
        assert not hasattr(model, "regime_head") and not hasattr(model, "vol_head")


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
                    "fusion", "tail_head", "regime_gate", "regime_moe", "total"}
        assert set(counts) == expected

    def test_total_equals_sum_of_parts(self, model):
        counts = model.count_parameters()
        assert counts["total"] == sum(v for k, v in counts.items() if k != "total")

    def test_eval_deterministic(self, model, inputs):
        with torch.no_grad():
            o1 = model(*inputs)
            o2 = model(*inputs)
        assert torch.allclose(o1["rv_forecast"], o2["rv_forecast"])


class TestSyncModelDims:
    """The model's input sizes are read off a sample, so the config cannot drift from the data."""

    def _sample(self):
        return {"surface": torch.zeros(6, 12, 20), "returns": torch.zeros(60, 7),
                "vol_history": torch.zeros(11), "market_state": torch.zeros(5), "anchors": torch.zeros(8)}

    def test_sizes_come_from_the_sample(self):
        from volregime.models.full_model import sync_model_dims
        cfg = {"model": {"context_encoder": {"macro_dim": 6}, "returns_encoder": {"input_dim": 8}}}
        sync_model_dims(cfg, self._sample())
        m = cfg["model"]
        assert m["context_encoder"]["macro_dim"] == 5 and m["context_encoder"]["vol_history_dim"] == 11
        assert m["returns_encoder"]["input_dim"] == 7 and m["surface_encoder"]["num_input_channels"] == 6
        assert m["anchor"]["n_features"] == 8

    def test_mismatches_are_reported(self):
        from volregime.models.full_model import sync_model_dims
        cfg = {"model": {"context_encoder": {"macro_dim": 6}, "returns_encoder": {"input_dim": 8}}}
        changed = sync_model_dims(cfg, self._sample())
        assert changed == {"context_encoder.macro_dim": (6, 5), "returns_encoder.input_dim": (8, 7)}

    def test_a_model_built_from_the_synced_config_accepts_the_sample(self):
        from volregime.models.full_model import sync_model_dims
        cfg = {"model": {}}
        sample = self._sample()
        sync_model_dims(cfg, sample)
        out = SurfaceAlphaModel(cfg).eval()(sample["surface"][None], sample["returns"][None],
                                            sample["vol_history"][None], sample["market_state"][None],
                                            anchors=sample["anchors"][None], regime=torch.tensor([2]))
        assert out["rv_forecast"].shape == (1,)
