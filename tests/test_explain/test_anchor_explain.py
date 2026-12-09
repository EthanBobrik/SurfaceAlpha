"""Tests for explain/anchor_explain.py — the anchor's coefficients and the gate table."""

import numpy as np
import pytest
import torch

from volregime.data.surface_factors import ANCHOR_COLUMNS
from volregime.explain.anchor_explain import anchor_coefficients, anchor_contributions, gate_table
from volregime.models.anchor import AnchorForecast
from volregime.models.regime_moe import RegimeGate
from volregime.portfolio.regime_rules import REGIME_INT_TO_NAME

TRUE_WEIGHTS = np.array([0.05, 0.10, 0.02, 0.10, 0.90])        # log_rv5, log_rv21, log_rv63, abs_r1, log_iv21
REGIMES = [REGIME_INT_TO_NAME[k] for k in range(6)]


def _fitted_anchor(qlike_level=True, seed=0):
    rng = np.random.default_rng(seed)
    anchors = rng.normal(size=(600, 8)).astype(np.float32)
    target = anchors[:, :5] @ TRUE_WEIGHTS - 3.0 + rng.normal(0, 0.05, 600)
    anchor = AnchorForecast(n_features=8, qlike_level=qlike_level)
    anchor.fit(anchors, target.astype(np.float32))
    return anchor, anchors


def _anchor_fitted_without_implied_vol(seed=0):
    """No training row has an implied vol, so the full tier cannot be fitted and plain HAR is the richest fitted one."""
    rng = np.random.default_rng(seed)
    anchors = rng.normal(size=(600, 8)).astype(np.float32)
    target = anchors[:, :4] @ TRUE_WEIGHTS[:4] - 3.0 + rng.normal(0, 0.05, 600)
    anchors[:, 4] = np.nan
    anchor = AnchorForecast(n_features=8)
    anchor.fit(anchors, target.astype(np.float32))
    return anchor, anchors


class TestAnchorCoefficients:
    def test_one_row_per_tier_with_named_columns(self):
        anchor, _ = _fitted_anchor()
        table = anchor_coefficients(anchor)
        assert list(table.columns) == ["tier", "features", "usable"] + ANCHOR_COLUMNS + ["intercept", "level_shift"]
        assert len(table) == len(anchor.tiers)

    def test_the_first_tier_recovers_the_weights(self):
        anchor, _ = _fitted_anchor()
        first = anchor_coefficients(anchor).iloc[0]
        assert first["features"] == "log_rv5, log_rv21, log_rv63, abs_r1, log_iv21"
        assert np.allclose(first[ANCHOR_COLUMNS[:5]].to_numpy(dtype=float), TRUE_WEIGHTS, atol=0.02)

    def test_features_a_tier_does_not_use_are_blank(self):
        anchor, _ = _fitted_anchor()
        table = anchor_coefficients(anchor)
        assert table.iloc[0][["term_slope", "skew", "fly"]].isna().all()
        assert table.iloc[-1][ANCHOR_COLUMNS].isna().all()             # the intercept-only tier

    def test_the_level_shift_is_reported_and_inside_the_intercept(self):
        shifted = anchor_coefficients(_fitted_anchor(qlike_level=True)[0]).iloc[0]
        plain = anchor_coefficients(_fitted_anchor(qlike_level=False)[0]).iloc[0]
        assert plain["level_shift"] == 0.0 and shifted["level_shift"] > 0.0
        assert shifted["intercept"] - plain["intercept"] == pytest.approx(shifted["level_shift"], abs=1e-5)

    def test_an_unfitted_anchor_is_refused(self):
        with pytest.raises(ValueError, match="not fitted"):
            anchor_coefficients(AnchorForecast(n_features=8))


class TestRichestFittedTier:
    def test_the_full_tier_when_it_was_fitted(self):
        from volregime.explain.anchor_explain import richest_fitted_tier
        assert richest_fitted_tier(_fitted_anchor()[0]) == 0

    def test_the_next_one_down_when_it_was_not(self):
        from volregime.explain.anchor_explain import richest_fitted_tier
        assert richest_fitted_tier(_anchor_fitted_without_implied_vol()[0]) == 1


class TestAnchorContributions:
    def test_contributions_add_up_to_the_forecast(self):
        """For a linear model, sum_j w_j (x_j - reference_j) is exactly forecast(x) - forecast(reference)."""
        anchor, train = _fitted_anchor()
        rows = np.random.default_rng(1).normal(size=(50, 8)).astype(np.float32)
        result = anchor_contributions(anchor, rows, reference=train)
        reference_row = torch.tensor(np.nanmean(train, axis=0, keepdims=True))
        expected = (anchor(torch.tensor(rows)) - anchor(reference_row)).numpy()
        assert np.allclose(result.per_sample.sum(axis=1), expected, atol=1e-4)

    def test_implied_vol_dominates_when_its_weight_does(self):
        anchor, train = _fitted_anchor()
        rows = np.random.default_rng(1).normal(size=(200, 8)).astype(np.float32)
        table = anchor_contributions(anchor, rows, reference=train).table
        assert table.iloc[0]["feature"] == "log_iv21"
        assert table["share"].sum() == pytest.approx(1.0)
        assert list(table["mean_abs_contribution"]) == sorted(table["mean_abs_contribution"], reverse=True)

    def test_features_outside_the_tier_are_not_listed(self):
        anchor, train = _fitted_anchor()
        table = anchor_contributions(anchor, train[:50], reference=train).table
        assert set(table["feature"]) == set(ANCHOR_COLUMNS[:5])

    def test_the_tier_explained_is_reported(self):
        anchor, train = _fitted_anchor()
        assert anchor_contributions(anchor, train[:50], reference=train).tier == 0

    def test_the_richest_fitted_tier_is_explained_when_the_full_one_was_not_fitted(self):
        anchor, train = _anchor_fitted_without_implied_vol()
        rows = np.random.default_rng(1).normal(size=(50, 8)).astype(np.float32)
        result = anchor_contributions(anchor, rows, reference=train)
        assert result.tier == 1 and result.features == ANCHOR_COLUMNS[:4]
        assert np.allclose(result.table.set_index("feature").loc[ANCHOR_COLUMNS[:4], "weight"], TRUE_WEIGHTS[:4], atol=0.02)
        reference_row = np.nanmean(train, axis=0, keepdims=True)
        reference_row[:, 4] = 0.0                                       # any value: the model cannot use this column
        expected = (anchor(torch.tensor(rows)) - anchor(torch.tensor(reference_row))).numpy()
        assert np.allclose(result.per_sample.sum(axis=1), expected, atol=1e-4)
        assert result.n_used == 50

    def test_rows_with_missing_features_are_left_out_and_counted(self):
        anchor, train = _fitted_anchor()
        rows = np.random.default_rng(1).normal(size=(40, 8)).astype(np.float32)
        rows[:10, 4] = np.nan                                          # no implied vol: falls to a poorer tier
        result = anchor_contributions(anchor, rows, reference=train)
        assert result.n_rows == 40 and result.n_used == 30
        assert result.per_sample.shape == (30, 5)


class TestGateTable:
    def test_rows_are_regimes_and_columns_are_their_experts(self):
        table = gate_table(RegimeGate(6, 6, 0.75))
        assert list(table.index) == REGIMES and list(table.columns) == [f"expert_{name}" for name in REGIMES]

    def test_a_fresh_gate_has_the_initial_weights(self):
        table = gate_table(RegimeGate(6, 6, 0.75))
        assert np.allclose(np.diag(table.to_numpy()), 0.75, atol=1e-5)
        assert np.allclose(table.sum(axis=1), 1.0, atol=1e-5)

    def test_several_gates_are_averaged(self):
        torch.manual_seed(0)
        gates = [RegimeGate(6, 6, 0.75), RegimeGate(6, 6, 0.75)]
        with torch.no_grad():
            gates[1].logits.add_(torch.randn(6, 6))
        expected = (gate_table(gates[0]).to_numpy() + gate_table(gates[1]).to_numpy()) / 2
        assert np.allclose(gate_table(gates).to_numpy(), expected, atol=1e-6)
