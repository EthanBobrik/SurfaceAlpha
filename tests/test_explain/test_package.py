"""The explain package offers the explanations that fit the V6 model, and only those."""

import pytest

pytest.importorskip("shap", reason="shap package not installed")

V6_NAMES = ("SHAPExplainer", "ShapResult", "context_feature_names", "REGIME_FEATURE_NAMES",
            "gradient_saliency", "attention_rollout", "rollout_patch_scores", "SurfaceAttributionResult",
            "anchor_coefficients", "anchor_contributions", "gate_table",
            "explain_fold", "across_folds", "trained_folds", "OUTPUT_FILES")


@pytest.mark.parametrize("name", V6_NAMES)
def test_v6_explanations_are_exported(name):
    import volregime.explain as explain
    assert hasattr(explain, name) and name in explain.__all__


@pytest.mark.parametrize("name", ("RegimeImportance", "RegimeImportanceResult", "GatingAnalysis", "GatingResult"))
def test_explanations_of_a_predicted_regime_are_gone(name):
    """Since V6 the regime is an input: there is no regime prediction left to explain."""
    import volregime.explain as explain
    assert not hasattr(explain, name) and name not in explain.__all__
