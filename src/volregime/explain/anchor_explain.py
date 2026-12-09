"""
Explanations that need no attribution method: the anchor forecast and the gate table.

Since V6 the forecast is `anchor + correction`. The anchor (models/anchor.py) is a linear
model fitted on the training fold, so it is explained exactly:

    anchor_coefficients   its weights, one row per fallback tier
    anchor_contributions  w_j * (x_j - reference_j) per sample: for a linear model this IS
                          the SHAP value against the reference mean, with no sampling

The regime is an input that routes the experts through a learned table
(models/regime_moe.RegimeGate); gate_table returns that table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..data.surface_factors import ANCHOR_COLUMNS
from ..models.anchor import AnchorForecast
from ..models.regime_moe import RegimeGate
from ..portfolio.regime_rules import REGIME_INT_TO_NAME


def _feature_names(n_features: int) -> list[str]:
    return list(ANCHOR_COLUMNS) if n_features == len(ANCHOR_COLUMNS) else [f"anchor_{j}" for j in range(n_features)]


def anchor_coefficients(anchor: AnchorForecast) -> pd.DataFrame:
    """
    The fitted anchor as a table: one row per tier, richest first.

    Columns: tier, features (the columns the tier uses), usable (had enough rows to be
    fitted), one weight column per anchor feature (NaN where the tier does not use it),
    intercept (includes the level shift) and level_shift (the QLIKE-level constant).
    """
    if not bool(anchor.fitted):
        raise ValueError("The anchor is not fitted: load a trained checkpoint first.")
    names = _feature_names(anchor.weights.shape[1])
    columns = anchor.columns.cpu().numpy()
    weights = np.where(columns, anchor.weights.cpu().numpy().astype(float), np.nan)
    table = pd.DataFrame(weights, columns=names)
    table.insert(0, "usable", anchor.usable.cpu().numpy())
    table.insert(0, "features", [", ".join(n for n, used in zip(names, row) if used) or "(intercept only)"
                                 for row in columns])
    table.insert(0, "tier", np.arange(len(table)))
    table["intercept"] = anchor.intercepts.cpu().numpy().astype(float)
    table["level_shift"] = float(anchor.level_shift)
    return table


def richest_fitted_tier(anchor: AnchorForecast) -> int:
    """
    Index of the richest tier that was fitted.

    A tier with too few complete training rows is skipped by the model and its
    weights stay at zero, so it must not be shown as if it were the anchor.
    """
    if not bool(anchor.fitted):
        raise ValueError("The anchor is not fitted: load a trained checkpoint first.")
    return int(np.flatnonzero(anchor.usable.cpu().numpy())[0])


@dataclass
class AnchorContributions:
    table: pd.DataFrame        # feature, weight, mean_abs_contribution, share; largest first
    per_sample: np.ndarray     # (n_used, n_features of the tier): w_j * (x_ij - reference_j)
    features: list[str]        # column names of per_sample
    n_rows: int                # rows passed in
    n_used: int                # rows that have every feature of the tier
    tier: int = 0              # the tier explained: the richest one that was fitted


def anchor_contributions(anchor: AnchorForecast, anchors: np.ndarray, reference: np.ndarray) -> AnchorContributions:
    """
    Exact attribution of the anchor forecast on the rows of `anchors`.

    Args:
        anchors:   (N, n_features) anchor features of the samples to explain
        reference: (M, n_features) anchor features of the training fold; contributions are
                   measured against their mean

    The richest fitted tier is explained (the full one, unless the training fold had too
    few rows with every feature). Only rows that have every feature of that tier are
    explained; the others use a fallback tier with different weights and are counted in
    n_rows - n_used.
    """
    tier = richest_fitted_tier(anchor)
    names = _feature_names(anchor.weights.shape[1])
    used = anchor.columns[tier].cpu().numpy()
    weights = anchor.weights[tier].cpu().numpy().astype(float)[used]
    features = [n for n, u in zip(names, used) if u]

    x = np.asarray(anchors, dtype=float)[:, used]
    ref = np.asarray(reference, dtype=float)[:, used]
    ref_mean = ref[np.isfinite(ref).all(axis=1)].mean(axis=0)
    complete = np.isfinite(x).all(axis=1)
    per_sample = (x[complete] - ref_mean) * weights

    mean_abs = np.abs(per_sample).mean(axis=0) if complete.any() else np.zeros(len(features))
    total = mean_abs.sum()
    table = pd.DataFrame({
        "feature": features,
        "weight": weights,
        "mean_abs_contribution": mean_abs,
        "share": mean_abs / total if total > 0 else np.nan,
    }).sort_values("mean_abs_contribution", ascending=False).reset_index(drop=True)
    return AnchorContributions(table, per_sample, features, int(len(x)), int(complete.sum()), tier)


def gate_table(gates: RegimeGate | list[RegimeGate]) -> pd.DataFrame:
    """
    Expert weights by regime: rows are the known regime, columns the experts, rows sum to 1.
    A list of gates (the members of an ensemble) is averaged.
    """
    gates = [gates] if isinstance(gates, RegimeGate) else list(gates)
    with torch.no_grad():
        weights = torch.stack([torch.softmax(g.logits, dim=-1) for g in gates]).mean(dim=0).cpu().numpy()
    n_regimes, n_experts = weights.shape
    regime_names = [REGIME_INT_TO_NAME.get(k, f"regime_{k}") for k in range(n_regimes)]
    # each expert starts as the specialist of the regime with the same index
    expert_names = [f"expert_{REGIME_INT_TO_NAME.get(k, k)}" for k in range(n_experts)]
    return pd.DataFrame(weights.astype(float), index=regime_names, columns=expert_names)
