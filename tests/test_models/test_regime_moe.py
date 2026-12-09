"""Tests for models/regime_moe.py — experts routed by the known regime."""

import pytest
import torch

from volregime.models.regime_moe import RegimeGate, RegimeMoE


class TestRegimeGate:
    def test_rows_sum_to_one(self):
        gate = RegimeGate()
        w = gate(torch.tensor([0, 3, 5, 5]), 4)
        assert w.shape == (4, 6) and torch.allclose(w.sum(dim=1), torch.ones(4), atol=1e-6)

    def test_starts_on_the_regimes_own_expert(self):
        w = RegimeGate(init_own_weight=0.75)(torch.arange(6), 6)
        assert torch.allclose(w.diagonal(), torch.full((6,), 0.75), atol=1e-5)
        assert torch.allclose(w[0, 1:], torch.full((5,), 0.05), atol=1e-5)

    def test_same_regime_same_weights(self):
        w = RegimeGate()(torch.tensor([2, 2, 4]), 3)
        assert torch.equal(w[0], w[1]) and not torch.equal(w[0], w[2])

    def test_no_regime_means_equal_weights(self):
        w = RegimeGate()(None, 5)
        assert torch.allclose(w, torch.full((5, 6), 1 / 6))

    def test_float_labels_are_accepted(self):
        gate = RegimeGate()
        assert torch.equal(gate(torch.tensor([4.0, 1.0]), 2), gate(torch.tensor([4, 1]), 2))

    def test_the_table_is_learned(self):
        gate = RegimeGate()
        w = gate(torch.tensor([1]), 1)
        w[0, 0].backward()
        assert gate.logits.grad is not None and gate.logits.grad[1].abs().sum() > 0
        assert gate.logits.grad[0].abs().sum() == 0                # other regimes' rows are untouched


class TestRegimeMoE:
    def test_experts_start_at_zero(self):
        moe = RegimeMoE(in_dim=16, zero_init=True)
        blended, experts = moe(torch.randn(5, 16), torch.full((5, 6), 1 / 6))
        assert torch.equal(blended, torch.zeros(5)) and torch.equal(experts, torch.zeros(5, 6))

    def test_experts_can_still_learn_from_zero(self):
        moe = RegimeMoE(in_dim=16, zero_init=True).train()
        blended, _ = moe(torch.randn(8, 16), torch.full((8, 6), 1 / 6))
        (blended - 1.0).pow(2).mean().backward()
        assert all(expert[-1].weight.grad.abs().sum() > 0 for expert in moe.experts)

    def test_blend_is_the_weighted_sum(self):
        moe = RegimeMoE(in_dim=16, zero_init=False).eval()
        weights = torch.softmax(torch.randn(5, 6), dim=1)
        blended, experts = moe(torch.randn(5, 16), weights)
        assert torch.allclose(blended, (weights * experts).sum(dim=1), atol=1e-6)

    def test_one_hot_weights_pick_one_expert(self):
        moe = RegimeMoE(in_dim=16, zero_init=False).eval()
        weights = torch.zeros(3, 6)
        weights[:, 4] = 1.0
        blended, experts = moe(torch.randn(3, 16), weights)
        assert torch.allclose(blended, experts[:, 4])


class TestRegimeAsADistribution:
    """A (batch, num_regimes) float tensor is a mixture of regimes: it mixes the rows of the table."""

    def _gate(self):
        torch.manual_seed(0)
        gate = RegimeGate(6, 6, 0.75)
        with torch.no_grad():
            gate.logits.add_(torch.randn(6, 6))
        return gate

    def test_one_hot_rows_match_the_labels(self):
        gate = self._gate()
        labels = torch.tensor([0, 3, 5])
        one_hot = torch.nn.functional.one_hot(labels, 6).float()
        assert torch.allclose(gate(one_hot, 3), gate(labels, 3))

    def test_a_mixture_mixes_the_rows(self):
        gate = self._gate()
        mixture = torch.tensor([[0.25, 0.75, 0.0, 0.0, 0.0, 0.0]])
        expected = 0.25 * gate(torch.tensor([0]), 1) + 0.75 * gate(torch.tensor([1]), 1)
        assert torch.allclose(gate(mixture, 1), expected)
        assert gate(mixture, 1).sum().item() == pytest.approx(1.0)

    def test_gradients_reach_the_mixture(self):
        gate = self._gate()
        mixture = torch.full((2, 6), 1.0 / 6.0, requires_grad=True)
        gate(mixture, 2)[:, 0].sum().backward()
        assert mixture.grad is not None and mixture.grad.abs().sum() > 0
