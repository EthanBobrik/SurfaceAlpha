"""
Anchor forecast: the linear benchmark the network corrects.

    log RV forecast = HAR terms + 21-day implied vol, fitted by OLS on the training fold

The coefficients are fixed buffers (fitted once per fold, saved in the checkpoint), not
trained. The network's output is ADDED to this forecast and starts at zero, so an
untrained model is exactly the benchmark and training can only move away from it where
the data supports it.

With qlike_level the intercept is raised by the QLIKE-optimal constant, so the anchor's
variance forecast is unbiased on the training fold (see baselines.har_rv.qlike_level_shift).
"""

import numpy as np
import torch
import torch.nn as nn

from ..baselines.har_rv import HAR_IV_TIERS, TieredOLS, qlike_level_shift


class AnchorForecast(nn.Module):
    def __init__(self, n_features: int = 8, tiers=HAR_IV_TIERS, qlike_level: bool = True):
        super().__init__()
        self.tiers = TieredOLS(tiers).tiers          # normalised, ends with the intercept-only tier
        self.qlike_level = bool(qlike_level)
        n_tiers = len(self.tiers)
        columns = torch.zeros(n_tiers, n_features, dtype=torch.bool)
        for i, cols in enumerate(self.tiers):
            columns[i, list(cols)] = True
        self.register_buffer("columns", columns)                       # which features each tier needs
        self.register_buffer("weights", torch.zeros(n_tiers, n_features))
        self.register_buffer("intercepts", torch.zeros(n_tiers))
        self.register_buffer("usable", torch.zeros(n_tiers, dtype=torch.bool))
        self.register_buffer("level_shift", torch.zeros(()))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, anchors: np.ndarray, target_log_rv: np.ndarray) -> None:
        """Fit on the TRAINING fold only. anchors: (N, n_features), target_log_rv: (N,)."""
        ols = TieredOLS(self.tiers).fit(anchors, target_log_rv)
        shift = qlike_level_shift(ols.predict(anchors), target_log_rv) if self.qlike_level else 0.0
        self.weights.copy_(torch.tensor(ols.weights, dtype=torch.float32))
        self.intercepts.copy_(torch.tensor(ols.intercepts + shift, dtype=torch.float32))
        self.usable.copy_(torch.tensor(ols.usable))
        self.level_shift.fill_(shift)
        self.fitted.fill_(True)

    def forward(self, anchors: torch.Tensor) -> torch.Tensor:
        """anchors: (batch, n_features), may contain NaN. Returns the log-RV forecast, (batch,)."""
        finite = torch.isfinite(anchors)
        values = torch.where(finite, anchors, torch.zeros_like(anchors))
        forecasts = values @ self.weights.T + self.intercepts                       # (batch, n_tiers)
        # a tier applies to a row when the row has every feature the tier needs
        applies = (finite.unsqueeze(1) | ~self.columns.unsqueeze(0)).all(dim=-1) & self.usable
        first = applies.float().argmax(dim=1, keepdim=True)                         # first (richest) tier
        return forecasts.gather(1, first).squeeze(1)
