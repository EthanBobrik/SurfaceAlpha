"""Tests for training/losses.py — SurfaceAlphaLoss and SingleTaskLoss."""

import numpy as np
import pytest
import torch

from volregime.training.losses import SurfaceAlphaLoss, SingleTaskLoss

B = 8


@pytest.fixture
def cfg():
    return {
        "loss_weights": {
            "lambda_vol": 1.0, "lambda_tail": 0.3,
            "lambda_reg": 0.2, "lambda_smooth": 0.05,
        },
        "huber_delta": 1.0,
    }


@pytest.fixture
def outputs():
    torch.manual_seed(0)
    return {
        "rv_forecast":   torch.randn(B),
        "tail_prob":     torch.sigmoid(torch.randn(B)),
        "regime_logits": torch.randn(B, 6),
        "regime_probs":  torch.softmax(torch.randn(B, 6), dim=-1),
        "expert_preds":  torch.randn(B, 6),
    }


@pytest.fixture
def batch():
    torch.manual_seed(1)
    return {
        "target_rv":     torch.randn(B),
        "target_tail":   torch.randint(0, 2, (B,)).float(),
        "target_regime": torch.randint(0, 6, (B,)),
    }


class TestSurfaceAlphaLossForward:
    def test_returns_tuple(self, cfg, outputs, batch):
        result = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert isinstance(result, tuple) and len(result) == 2

    def test_total_is_scalar_tensor(self, cfg, outputs, batch):
        total, _ = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert isinstance(total, torch.Tensor) and total.ndim == 0

    def test_total_positive(self, cfg, outputs, batch):
        total, _ = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert total.item() > 0

    def test_component_keys(self, cfg, outputs, batch):
        _, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert set(c) == {"vol", "tail", "regime", "smooth", "total"}

    def test_components_non_negative(self, cfg, outputs, batch):
        _, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        for k, v in c.items():
            assert v >= 0.0, f"component '{k}' = {v} is negative"

    def test_total_equals_weighted_sum(self, cfg, outputs, batch):
        total, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        w = cfg["loss_weights"]
        expected = (
            w["lambda_vol"]    * c["vol"]
            + w["lambda_tail"]   * c["tail"]
            + w["lambda_reg"]    * c["regime"]
            + w["lambda_smooth"] * c["smooth"]
        )
        assert np.isclose(total.item(), expected, rtol=1e-5)

    def test_gradients_flow_to_rv_and_logits(self, cfg, batch):
        rv     = torch.randn(B, requires_grad=True)
        logits = torch.randn(B, 6, requires_grad=True)
        out = {
            "rv_forecast":   rv,
            "tail_prob":     torch.sigmoid(torch.randn(B)),
            "regime_logits": logits,
            "regime_probs":  torch.softmax(logits.detach(), dim=-1),
            "expert_preds":  torch.randn(B, 6),
        }
        SurfaceAlphaLoss(cfg)(out, batch)[0].backward()
        assert rv.grad is not None and logits.grad is not None


class TestSurfaceAlphaLossConfig:
    def test_lambda_vol_zero_excludes_vol_term(self):
        cfg = {"loss_weights": {"lambda_vol": 0.0, "lambda_tail": 1.0,
                                 "lambda_reg": 1.0, "lambda_smooth": 0.0}}
        out = {
            "rv_forecast":   torch.randn(B),
            "tail_prob":     torch.full((B,), 0.5),
            "regime_logits": torch.randn(B, 6),
            "regime_probs":  torch.softmax(torch.randn(B, 6), -1),
            "expert_preds":  torch.zeros(B, 6),
        }
        btch = {"target_rv": torch.randn(B), "target_tail": torch.zeros(B),
                "target_regime": torch.zeros(B, dtype=torch.long)}
        total, c = SurfaceAlphaLoss(cfg)(out, btch)
        assert np.isclose(total.item(), c["tail"] + c["regime"], rtol=1e-5)

    def test_identical_experts_zero_smooth(self):
        cfg = {"loss_weights": {"lambda_vol": 1.0, "lambda_tail": 0.3,
                                 "lambda_reg": 0.2, "lambda_smooth": 0.05}}
        out = {
            "rv_forecast":   torch.zeros(B),
            "tail_prob":     torch.full((B,), 0.5),
            "regime_logits": torch.zeros(B, 6),
            "regime_probs":  torch.full((B, 6), 1/6),
            "expert_preds":  torch.ones(B, 6),   # zero variance over experts
        }
        btch = {"target_rv": torch.zeros(B), "target_tail": torch.zeros(B),
                "target_regime": torch.zeros(B, dtype=torch.long)}
        _, c = SurfaceAlphaLoss(cfg)(out, btch)
        assert np.isclose(c["smooth"], 0.0, atol=1e-6)

    def test_empty_cfg_uses_defaults(self):
        loss = SurfaceAlphaLoss({})
        assert loss.lambda_vol    == 1.0
        assert loss.lambda_tail   == 0.3
        assert loss.lambda_reg    == 0.2
        assert loss.lambda_smooth == 0.05


class TestSingleTaskLoss:
    def test_perfect_prediction_near_zero(self):
        t = torch.tensor([1.0, 2.0, 3.0])
        assert SingleTaskLoss()(t, t).item() < 1e-6

    def test_scalar_output(self):
        assert SingleTaskLoss()(torch.randn(16), torch.randn(16)).ndim == 0

    def test_positive_for_errors(self):
        assert SingleTaskLoss()(torch.ones(10), torch.zeros(10)).item() > 0

    def test_gradient_flows(self):
        pred = torch.randn(8, requires_grad=True)
        SingleTaskLoss()(pred, torch.zeros(8)).backward()
        assert pred.grad is not None

    def test_small_delta_lower_loss_large_errors(self):
        pred, tgt = torch.tensor([10.0]), torch.tensor([0.0])
        assert SingleTaskLoss(0.1)(pred, tgt).item() < SingleTaskLoss(10.0)(pred, tgt).item()
