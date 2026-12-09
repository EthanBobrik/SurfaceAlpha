"""
Mixture of experts routed by the market regime.

Each of K experts produces its own correction to the anchor forecast, and the gate
blends them:
    correction = sum_k w_k * correction_k

The regime (bull / bear / sideways x quiet / volatile) is a rule on trailing prices and
VIX, so it is KNOWN on the sample date. It is therefore an input: the gate looks the
weights up in a learned table with one row per regime. Up to V5 a head had to predict
the regime first; it scored at the majority-class rate.

    0 bull_quiet    1 bull_volatile    2 bear_quiet
    3 bear_volatile 4 sideways_quiet   5 sideways_volatile
"""

import math

import torch
import torch.nn as nn


class RegimeGate(nn.Module):
    """
    Expert weights from the known regime.

    A learned (num_regimes x num_experts) table of logits, softmaxed per row. It starts
    with weight init_own_weight on the regime's own expert and the rest spread evenly,
    and can learn to share experts between regimes. Without a regime every expert gets
    the same weight.
    """

    def __init__(self, num_regimes: int = 6, num_experts: int = 6, init_own_weight: float = 0.75):
        super().__init__()
        self.num_experts = num_experts
        table = torch.zeros(num_regimes, num_experts)
        if num_experts > 1 and 0.0 < init_own_weight < 1.0:
            own = math.log(init_own_weight * (num_experts - 1) / (1.0 - init_own_weight))
            for regime in range(num_regimes):
                table[regime, regime % num_experts] = own
        self.logits = nn.Parameter(table)

    def forward(self, regime: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        """
        regime: (batch,) integer labels, a (batch, num_regimes) float distribution over the
        regimes (it mixes the rows of the table; the attribution code interpolates between
        regimes this way), or None. Returns (batch, num_experts), rows sum to 1.
        """
        if regime is None:
            return self.logits.new_full((batch_size, self.num_experts), 1.0 / self.num_experts)
        table = torch.softmax(self.logits, dim=-1)
        if regime.dim() == 2:
            return regime.to(table.dtype) @ table
        return table[regime.long().clamp(0, self.logits.shape[0] - 1)]


class RegimeMoE(nn.Module):
    def __init__(self, in_dim: int = 128, num_experts: int = 6, expert_hidden_dim: int = 32,
                 expert_num_layers: int = 2, dropout: float = 0.1, zero_init: bool = True):
        super().__init__()
        self.experts = nn.ModuleList([
            self._make_expert(in_dim, expert_hidden_dim, expert_num_layers, dropout) for _ in range(num_experts)
        ])
        if zero_init:
            # every expert starts at exactly zero, so the untrained model IS the anchor forecast
            for expert in self.experts:
                nn.init.zeros_(expert[-1].weight)
                nn.init.zeros_(expert[-1].bias)

    @staticmethod
    def _make_expert(in_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> nn.Module:
        layers, d = [], in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, gate_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z:            (batch, in_dim)
            gate_weights: (batch, K), rows sum to 1
        Returns:
            blended:      (batch,)   weighted expert mixture
            expert_preds: (batch, K) individual expert outputs
        """
        expert_preds = torch.stack([e(z).squeeze(-1) for e in self.experts], dim=1)   # (batch, K)
        blended = (gate_weights * expert_preds).sum(dim=1)
        return blended, expert_preds
