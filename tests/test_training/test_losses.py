"""Tests for training/losses.py — qlike_loss, SurfaceAlphaLoss and SingleTaskLoss."""

import numpy as np
import pytest
import torch

from volregime.evaluation.forecast_metrics import qlike
from volregime.training.losses import SurfaceAlphaLoss, SingleTaskLoss, qlike_loss

B = 8


@pytest.fixture
def cfg():
    return {"loss": {"vol": "qlike"}, "loss_weights": {"lambda_vol": 1.0, "lambda_tail": 0.3}}


@pytest.fixture
def outputs():
    torch.manual_seed(0)
    return {"rv_forecast": torch.randn(B) - 3.0, "tail_prob": torch.sigmoid(torch.randn(B))}


@pytest.fixture
def batch():
    torch.manual_seed(1)
    return {"target_rv": torch.randn(B) - 3.0, "target_tail": torch.randint(0, 2, (B,)).float()}


class TestQlikeLoss:
    def test_zero_for_a_perfect_forecast(self):
        y = torch.linspace(-4, -2, 10)
        assert torch.allclose(qlike_loss(y, y), torch.zeros(10), atol=1e-6)

    def test_positive_otherwise(self):
        y = torch.zeros(5)
        assert (qlike_loss(torch.tensor([-1.0, -0.3, 0.2, 0.9, 2.0]), y) > 0).all()

    def test_forecasting_too_low_costs_more_than_too_high(self):
        y = torch.zeros(1)
        assert qlike_loss(torch.tensor([-0.5]), y) > qlike_loss(torch.tensor([0.5]), y)

    def test_same_ranking_as_the_evaluation_metric(self):
        # identical to forecast_metrics.qlike up to a term that does not involve the forecast
        rng = np.random.default_rng(0)
        y = rng.normal(-3, 0.5, 200)
        a, b = y + rng.normal(0, 0.3, 200), y + rng.normal(0.1, 0.4, 200)
        diff_metric = qlike(a, y) - qlike(b, y)
        diff_loss = (qlike_loss(torch.tensor(a), torch.tensor(y), None).mean()
                     - qlike_loss(torch.tensor(b), torch.tensor(y), None).mean()).item()
        assert diff_loss == pytest.approx(diff_metric, rel=1e-6)

    def test_exact_below_the_cap(self):
        p, y = torch.tensor([-1.0, 0.0, 1.5]), torch.tensor([0.5, 0.0, -1.0])
        assert torch.allclose(qlike_loss(p, y, linear_above=2.0), qlike_loss(p, y, linear_above=None))

    def test_linear_above_the_cap(self):
        y = torch.tensor([3.0, 4.0, 5.0])                           # d = 3, 4, 5 with a forecast of 0
        capped = qlike_loss(torch.zeros(3), y, linear_above=2.0)
        assert capped[1] - capped[0] == pytest.approx((capped[2] - capped[1]).item(), rel=1e-5)
        assert (capped < qlike_loss(torch.zeros(3), y, linear_above=None)).all()

    def test_continuous_at_the_cap(self):
        y = torch.tensor([2.0 - 1e-4, 2.0 + 1e-4])
        capped = qlike_loss(torch.zeros(2), y, linear_above=2.0)
        assert capped[1] - capped[0] == pytest.approx(0.0, abs=0.05)

    def test_gradient_still_raises_a_forecast_that_is_far_too_low(self):
        pred = torch.tensor([0.0], requires_grad=True)
        qlike_loss(pred, torch.tensor([5.0]), linear_above=2.0).sum().backward()
        assert pred.grad.item() < 0                                  # descending the loss raises the forecast


class TestSurfaceAlphaLossForward:
    def test_returns_tuple(self, cfg, outputs, batch):
        result = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert isinstance(result, tuple) and len(result) == 2

    def test_total_is_scalar_tensor(self, cfg, outputs, batch):
        total, _ = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert isinstance(total, torch.Tensor) and total.ndim == 0

    def test_component_keys(self, cfg, outputs, batch):
        _, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert set(c) == {"vol", "tail", "total"}

    def test_components_non_negative(self, cfg, outputs, batch):
        _, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert c["vol"] >= 0.0 and c["tail"] >= 0.0

    def test_total_equals_weighted_sum(self, cfg, outputs, batch):
        total, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        w = cfg["loss_weights"]
        assert np.isclose(total.item(), w["lambda_vol"] * c["vol"] + w["lambda_tail"] * c["tail"], rtol=1e-5)

    def test_vol_component_is_the_mean_qlike(self, cfg, outputs, batch):
        _, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert c["vol"] == pytest.approx(qlike_loss(outputs["rv_forecast"], batch["target_rv"]).mean().item(), rel=1e-6)

    def test_gradient_flows_to_the_forecast(self, cfg, batch):
        rv = torch.randn(B, requires_grad=True)
        out = {"rv_forecast": rv, "tail_prob": torch.sigmoid(torch.randn(B))}
        SurfaceAlphaLoss(cfg)(out, batch)[0].backward()
        assert rv.grad is not None and rv.grad.abs().sum() > 0

    def test_no_regime_term(self, cfg, outputs, batch):
        # the regime is an input now: neither regime logits nor regime targets are needed
        total, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert "regime" not in c and torch.isfinite(total)


class TestSurfaceAlphaLossConfig:
    def test_lambda_vol_zero_excludes_vol_term(self, outputs, batch):
        cfg = {"loss_weights": {"lambda_vol": 0.0, "lambda_tail": 1.0}}
        total, c = SurfaceAlphaLoss(cfg)(outputs, batch)
        assert np.isclose(total.item(), c["tail"], rtol=1e-5)

    def test_huber_option(self, outputs, batch):
        cfg = {"loss": {"vol": "huber"}, "huber_delta": 0.5, "loss_weights": {"lambda_vol": 1.0, "lambda_tail": 0.0}}
        total, _ = SurfaceAlphaLoss(cfg)(outputs, batch)
        expected = torch.nn.HuberLoss(delta=0.5)(outputs["rv_forecast"], batch["target_rv"])
        assert total.item() == pytest.approx(expected.item(), rel=1e-6)

    def test_unknown_vol_loss_is_an_error(self):
        with pytest.raises(ValueError, match="qlike"):
            SurfaceAlphaLoss({"loss": {"vol": "mse"}})

    def test_exact_qlike_when_the_cap_is_null(self):
        loss = SurfaceAlphaLoss({"loss": {"vol": "qlike", "qlike_linear_above": None}})
        out = {"rv_forecast": torch.zeros(1), "tail_prob": torch.full((1,), 0.5)}
        _, c = loss(out, {"target_rv": torch.tensor([4.0]), "target_tail": torch.zeros(1)})
        assert c["vol"] == pytest.approx(float(np.exp(8.0) - 8.0 - 1.0), rel=1e-5)

    def test_empty_cfg_uses_defaults(self):
        loss = SurfaceAlphaLoss({})
        assert loss.lambda_vol == 1.0 and loss.lambda_tail == 0.1
        assert loss.vol_loss == "qlike" and loss.qlike_linear_above == 2.0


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
