"""
SHAP attribution for the context features and the regime.

Since V6 the forecast is `anchor + correction`. The anchor is a fixed linear model and
is explained exactly by its coefficients (explain/anchor_explain.py). This module
explains what the NETWORK adds: by default the output is `rv_residual`, the correction.

The explained input is one row per sample:

    [ vol_history (11) | market_state (5 in V6) | regime one-hot (6) ]

The surface, the returns window and the anchor features are held at a baseline. The
regime is known on the sample date and routes the experts, so it is explained next to
the context features: a one-hot row picks one row of the gate table, and the mixtures
SHAP interpolates through are mixtures of those rows (models/regime_moe.RegimeGate).

GradientExplainer (expected gradients) is used because the model is a PyTorch module:
gradients are cheap, KernelExplainer would need thousands of forward passes.

Usage:
    explainer = SHAPExplainer(model, background, surface_baseline, returns_baseline, device,
                              anchors_baseline=anchors_baseline, feature_names=names)
    result = explainer.explain(inputs)          # result.shap_values: (N, n_features)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap
import torch
import torch.nn as nn

from ..data.feature_eng import market_state_feature_names
from ..data.samples import VOL_HISTORY_COLUMNS
from ..portfolio.regime_rules import REGIME_INT_TO_NAME

VOL_HISTORY_DIM = len(VOL_HISTORY_COLUMNS)
NUM_REGIMES = len(REGIME_INT_TO_NAME)
REGIME_FEATURE_NAMES: list[str] = [f"regime={REGIME_INT_TO_NAME[k]}" for k in range(NUM_REGIMES)]


def context_feature_names(data_cfg: dict) -> list[str]:
    """Names of [vol_history | market_state] for a data config, in the order the samples store them."""
    return list(VOL_HISTORY_COLUMNS) + market_state_feature_names(data_cfg.get("market_state", {}))


# the V6 layout (configs/data.yaml): no T-bill rate among the market-state features
DEFAULT_FEATURE_NAMES: list[str] = context_feature_names({"market_state": {
    "vix": True, "spy_return": True, "risk_free_rate": False,
    "spy_pct_from_ma200": True, "spy_adx14": True, "spy_atr_ratio": True,
}})


@dataclass
class ShapResult:
    shap_values: np.ndarray    # (N, n_features)
    base_values: np.ndarray    # (N,) mean output over the background
    data: np.ndarray           # (N, n_features) the explained inputs
    feature_names: list[str]
    output_name: str


class _ContextWrapper(nn.Module):
    """
    The model as a function of [vol_history | market_state | regime distribution] alone.

    Args:
        model:            SurfaceAlphaModel or training.ensemble.MeanEnsemble
        surface_baseline: (1, 6, 12, 20)
        returns_baseline: (1, L, F)
        anchors_baseline: (1, n_anchor_features) or None; only matters for 'rv_forecast'
        output:           'rv_residual' (the network's correction) | 'rv_forecast' | 'tail_prob'
        num_regimes:      width of the trailing regime block; 0 = no block, experts weighted equally
    """

    def __init__(
        self,
        model: nn.Module,
        surface_baseline: torch.Tensor,
        returns_baseline: torch.Tensor,
        anchors_baseline: torch.Tensor | None = None,
        output: str = "rv_residual",
        vol_history_dim: int = VOL_HISTORY_DIM,
        num_regimes: int = NUM_REGIMES,
    ):
        super().__init__()
        self.model = model
        self.register_buffer("surface_baseline", surface_baseline)
        self.register_buffer("returns_baseline", returns_baseline)
        self.register_buffer("anchors_baseline", anchors_baseline)
        self.output = output
        self.vh_dim = vol_history_dim
        self.num_regimes = num_regimes

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """inputs: (B, vh + market + num_regimes). Returns (B, 1), the shape SHAP expects."""
        if self.output.startswith("regime_"):
            raise ValueError(
                f"Cannot explain {self.output!r}: the regime is an input since V6, not a model output. "
                "Explain 'rv_residual', 'rv_forecast' or 'tail_prob'."
            )
        if self.output not in ("rv_residual", "rv_forecast", "tail_prob"):
            raise ValueError(f"Unknown output target: {self.output!r}")

        B = inputs.shape[0]
        n_context = inputs.shape[1] - self.num_regimes
        # a missing value is left to the model, whose input scaler reads it as the training mean
        context = inputs[:, :n_context]
        regime = inputs[:, n_context:] if self.num_regimes else None
        anchors = self.anchors_baseline.expand(B, -1) if self.anchors_baseline is not None else None

        out = self.model(
            self.surface_baseline.expand(B, -1, -1, -1),
            self.returns_baseline.expand(B, -1, -1),
            context[:, : self.vh_dim],
            context[:, self.vh_dim:],
            anchors=anchors,
            regime=regime,
        )
        return out[self.output].unsqueeze(-1)


class SHAPExplainer:
    """
    Expected-gradients SHAP for the context features and the regime.

    Args:
        model:            trained SurfaceAlphaModel or MeanEnsemble (eval mode)
        background:       (K, n_features) rows in the explained-input layout, from the training set
        surface_baseline: (1, 6, 12, 20) mean training surface
        returns_baseline: (1, L, F) mean training returns window
        device:           torch device
        output:           'rv_residual' | 'rv_forecast' | 'tail_prob'
        feature_names:    one name per column of `background`
                          (default: DEFAULT_FEATURE_NAMES + REGIME_FEATURE_NAMES)
        anchors_baseline: (1, n_anchor_features) mean training anchor features
        num_regimes:      width of the trailing regime block (0 = none)
    """

    def __init__(
        self,
        model: nn.Module,
        background: np.ndarray,
        surface_baseline: torch.Tensor,
        returns_baseline: torch.Tensor,
        device: torch.device,
        output: str = "rv_residual",
        feature_names: list[str] | None = None,
        vol_history_dim: int = VOL_HISTORY_DIM,
        anchors_baseline: torch.Tensor | None = None,
        num_regimes: int = NUM_REGIMES,
    ):
        model.eval()
        self.device = device
        self.output = output
        self.num_regimes = num_regimes
        self._background = background

        if feature_names is None:
            feature_names = DEFAULT_FEATURE_NAMES + (REGIME_FEATURE_NAMES if num_regimes else [])
        if len(feature_names) != background.shape[1]:
            raise ValueError(
                f"{len(feature_names)} feature names for {background.shape[1]} input columns. "
                "Build the names from the data config with context_feature_names()."
            )
        self.feature_names = list(feature_names)

        self.wrapper = _ContextWrapper(
            model,
            surface_baseline.to(device),
            returns_baseline.to(device),
            anchors_baseline=anchors_baseline.to(device) if anchors_baseline is not None else None,
            output=output,
            vol_history_dim=vol_history_dim,
            num_regimes=num_regimes,
        ).to(device)
        self.wrapper.eval()

        bg_tensor = torch.tensor(background, dtype=torch.float32, device=device)
        self.explainer = shap.GradientExplainer(self.wrapper, bg_tensor)

    def explain(self, inputs: np.ndarray, n_samples: int = 200, seed: int | None = None) -> ShapResult:
        """
        SHAP values for (N, n_features) rows in the explained-input layout.

        The values are a Monte Carlo estimate over `n_samples` draws per row; `seed` fixes the draws.
        """
        x = torch.tensor(inputs, dtype=torch.float32, device=self.device)
        shap_vals = self.explainer.shap_values(x, nsamples=n_samples, rseed=seed)
        # a (B, 1) output comes back as a list with one array, or with a trailing axis of length 1
        shap_arr = np.array(shap_vals[0] if isinstance(shap_vals, list) else shap_vals)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr.squeeze(-1)

        with torch.no_grad():
            bg = torch.tensor(self._background, dtype=torch.float32, device=self.device)
            base_val = float(self.wrapper(bg).mean().item())

        return ShapResult(
            shap_values=shap_arr,
            base_values=np.full(len(inputs), base_val),
            data=np.asarray(inputs),
            feature_names=self.feature_names,
            output_name=self.output,
        )

    def mean_absolute_importance(self, result: ShapResult) -> dict[str, float]:
        """Global importance: mean |SHAP| per input column, sorted descending."""
        importance = np.abs(result.shap_values).mean(axis=0)
        return dict(sorted(zip(result.feature_names, importance.tolist()), key=lambda kv: kv[1], reverse=True))

    def grouped_importance(self, result: ShapResult) -> dict[str, float]:
        """
        Like mean_absolute_importance, with the regime columns added up into one "regime"
        entry (the one-hot columns of a sample are one fact, not six).
        """
        n_context = result.shap_values.shape[1] - self.num_regimes
        importance = dict(zip(result.feature_names[:n_context],
                              np.abs(result.shap_values[:, :n_context]).mean(axis=0).tolist()))
        if self.num_regimes:
            importance["regime"] = float(np.abs(result.shap_values[:, n_context:].sum(axis=1)).mean())
        return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))

    def to_shap_explanation(self, result: ShapResult) -> shap.Explanation:
        """Convert to shap.Explanation for use with shap.plots.*"""
        return shap.Explanation(
            values=result.shap_values,
            base_values=result.base_values,
            data=result.data,
            feature_names=result.feature_names,
        )
