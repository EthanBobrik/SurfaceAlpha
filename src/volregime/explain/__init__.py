"""
Explanations of the V6 forecast, `anchor + correction`.

    anchor_explain   the anchor's coefficients and exact contributions; the gate table
    shap_tabular     SHAP of the correction on the context features and the regime
    vit_attribution  gradient saliency and attention rollout on the IV surface
    pipeline         all of the above for one fold of a run (scripts/explain.py)
"""

from .anchor_explain import AnchorContributions, anchor_coefficients, anchor_contributions, gate_table
from .pipeline import OUTPUT_FILES, across_folds, explain_fold, fold_window, trained_folds
from .shap_tabular import (
    DEFAULT_FEATURE_NAMES,
    REGIME_FEATURE_NAMES,
    SHAPExplainer,
    ShapResult,
    context_feature_names,
)
from .vit_attribution import (
    SURFACE_CHANNELS,
    SurfaceAttributionResult,
    attention_rollout,
    gradient_saliency,
    rollout_patch_scores,
)

__all__ = [
    "AnchorContributions",
    "anchor_coefficients",
    "anchor_contributions",
    "gate_table",
    "OUTPUT_FILES",
    "across_folds",
    "explain_fold",
    "fold_window",
    "trained_folds",
    "DEFAULT_FEATURE_NAMES",
    "REGIME_FEATURE_NAMES",
    "SHAPExplainer",
    "ShapResult",
    "context_feature_names",
    "SURFACE_CHANNELS",
    "SurfaceAttributionResult",
    "attention_rollout",
    "gradient_saliency",
    "rollout_patch_scores",
]
