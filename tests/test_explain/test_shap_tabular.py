"""Tests for explain/shap_tabular.py — SHAP for the context features and the regime."""

import numpy as np
import pytest
import torch

from volregime.models.full_model import SurfaceAlphaModel

CFG = {
    "model": {
        "surface_encoder": {"embed_dim": 16, "num_heads": 2, "num_layers": 1, "mlp_ratio": 2.0, "dropout": 0.0},
        "returns_encoder": {"backbone": "gru", "input_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
        "context_encoder": {"vol_history_dim": 11, "macro_dim": 5, "vol_hidden_dim": 16,
                            "macro_hidden_dim": 8, "output_dim": 8, "dropout": 0.0},
        "fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
        "output_heads": {"tail_head": {"hidden_dim": 8, "num_layers": 1}},
        # experts start at zero by default: an untrained model would then have nothing to explain
        "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1, "zero_init": False},
    }
}
V6_MARKET_STATE = {"vix": True, "spy_return": True, "risk_free_rate": False,
                   "spy_pct_from_ma200": True, "spy_adx14": True, "spy_atr_ratio": True}
N_CONTEXT = 16      # 11 vol-history + 5 market-state features
N_REGIMES = 6
N_INPUT = N_CONTEXT + N_REGIMES


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = SurfaceAlphaModel(CFG).eval()
    with torch.no_grad():                      # make the gate rows differ visibly
        m.regime_gate.logits.add_(torch.randn(6, 6))
    rng = np.random.default_rng(0)
    anchors = rng.normal(size=(300, 8)).astype(np.float32)
    m.anchor.fit(anchors, (anchors[:, :5].sum(axis=1) - 3.0).astype(np.float32))
    # a fitted scaler, with context means well away from zero: a missing value must not read as raw 0
    m.input_scaler.fit(rng.normal(size=(300, 6, 12, 20)).astype(np.float32), rng.normal(size=(300, 60, 8)).astype(np.float32),
                       rng.normal(2.0, 1.0, size=(300, 11)).astype(np.float32), rng.normal(2.0, 1.0, size=(300, 5)).astype(np.float32))
    return m


@pytest.fixture()
def baselines():
    torch.manual_seed(1)
    return {"surface": torch.randn(1, 6, 12, 20), "returns": torch.randn(1, 60, 8), "anchors": torch.randn(1, 8)}


def _inputs(n, regime=None, seed=2):
    """(n, 22): random context followed by a one-hot regime."""
    torch.manual_seed(seed)
    regime = torch.randint(0, N_REGIMES, (n,)) if regime is None else torch.as_tensor(regime)
    return torch.cat([torch.randn(n, N_CONTEXT), torch.nn.functional.one_hot(regime, N_REGIMES).float()], dim=1), regime


def _wrapper(model, baselines, **kwargs):
    from volregime.explain.shap_tabular import _ContextWrapper
    return _ContextWrapper(model, baselines["surface"], baselines["returns"],
                           anchors_baseline=baselines["anchors"], **kwargs).eval()


class TestFeatureNames:
    def test_context_names_follow_the_data_config(self):
        from volregime.data.samples import VOL_HISTORY_COLUMNS
        from volregime.explain.shap_tabular import context_feature_names
        names = context_feature_names({"market_state": V6_MARKET_STATE})
        assert names == VOL_HISTORY_COLUMNS + ["vix", "spy_return", "spy_pct_from_ma200", "spy_adx14", "spy_atr_ratio"]

    def test_the_tbill_rate_is_listed_only_when_it_is_a_feature(self):
        from volregime.explain.shap_tabular import context_feature_names
        assert "risk_free_rate" not in context_feature_names({"market_state": V6_MARKET_STATE})
        assert "risk_free_rate" in context_feature_names({"market_state": {**V6_MARKET_STATE, "risk_free_rate": True}})

    def test_regime_columns_are_named_after_the_regimes(self):
        from volregime.explain.shap_tabular import REGIME_FEATURE_NAMES
        assert REGIME_FEATURE_NAMES == ["regime=bull_quiet", "regime=bull_volatile", "regime=bear_quiet",
                                        "regime=bear_volatile", "regime=sideways_quiet", "regime=sideways_volatile"]


class TestContextWrapper:
    def test_output_is_one_column(self, model, baselines):
        x, _ = _inputs(5)
        assert _wrapper(model, baselines)(x).shape == (5, 1)       # SHAP wants (batch, outputs)

    def test_default_output_is_the_network_correction(self, model, baselines):
        x, regime = _inputs(4)
        direct = model(baselines["surface"].expand(4, -1, -1, -1), baselines["returns"].expand(4, -1, -1),
                       x[:, :11], x[:, 11:N_CONTEXT], anchors=baselines["anchors"].expand(4, -1), regime=regime)
        assert torch.allclose(_wrapper(model, baselines)(x).squeeze(-1), direct["rv_residual"], atol=1e-6)

    def test_rv_forecast_adds_the_anchor_of_the_baseline(self, model, baselines):
        x, _ = _inputs(3)
        correction = _wrapper(model, baselines)(x)
        forecast = _wrapper(model, baselines, output="rv_forecast")(x)
        anchor = model.anchor(baselines["anchors"])
        assert torch.allclose(forecast - correction, anchor.expand(3).unsqueeze(-1), atol=1e-6)

    def test_the_regime_block_routes_the_experts(self, model, baselines):
        x0, _ = _inputs(3, regime=[0, 0, 0])
        x3, _ = _inputs(3, regime=[3, 3, 3])
        wrapper = _wrapper(model, baselines)
        assert not torch.allclose(wrapper(x0), wrapper(x3))

    def test_without_a_regime_block_the_experts_are_weighted_equally(self, model, baselines):
        x, _ = _inputs(3)
        context = x[:, :N_CONTEXT]
        direct = model(baselines["surface"].expand(3, -1, -1, -1), baselines["returns"].expand(3, -1, -1),
                       context[:, :11], context[:, 11:], anchors=baselines["anchors"].expand(3, -1))
        out = _wrapper(model, baselines, num_regimes=0)(context)
        assert torch.allclose(out.squeeze(-1), direct["rv_residual"], atol=1e-6)

    def test_tail_prob_is_a_probability(self, model, baselines):
        x, _ = _inputs(6)
        out = _wrapper(model, baselines, output="tail_prob")(x)
        assert out.shape == (6, 1) and (out >= 0).all() and (out <= 1).all()

    def test_a_missing_context_value_is_left_to_the_model(self, model, baselines):
        """The model reads a missing value as the training mean; the wrapper must not turn it into a raw 0 first."""
        x, regime = _inputs(2)
        holes = x.clone()
        holes[:, 3] = float("nan")
        direct = model(baselines["surface"].expand(2, -1, -1, -1), baselines["returns"].expand(2, -1, -1),
                       holes[:, :11], holes[:, 11:N_CONTEXT], anchors=baselines["anchors"].expand(2, -1), regime=regime)
        out = _wrapper(model, baselines)(holes).squeeze(-1)
        assert torch.isfinite(out).all() and torch.allclose(out, direct["rv_residual"], atol=1e-6)
        as_zero = x.clone()
        as_zero[:, 3] = 0.0
        assert not torch.allclose(out, _wrapper(model, baselines)(as_zero).squeeze(-1), atol=1e-6)

    def test_a_regime_output_is_refused(self, model, baselines):
        with pytest.raises(ValueError, match="regime is an input"):
            _wrapper(model, baselines, output="regime_2")(_inputs(2)[0])

    def test_an_unknown_output_is_refused(self, model, baselines):
        with pytest.raises(ValueError, match="Unknown output target"):
            _wrapper(model, baselines, output="nonsense")(_inputs(2)[0])

    def test_baselines_are_buffers(self, model, baselines):
        names = [name for name, _ in _wrapper(model, baselines).named_buffers()]
        assert {"surface_baseline", "returns_baseline", "anchors_baseline"} <= set(names)


shap = pytest.importorskip("shap", reason="shap package not installed")


def _explainer(model, baselines, n_background=12, **kwargs):
    from volregime.explain.shap_tabular import SHAPExplainer
    background, _ = _inputs(n_background, seed=3)
    return SHAPExplainer(model=model, background=background.numpy(), surface_baseline=baselines["surface"],
                         returns_baseline=baselines["returns"], anchors_baseline=baselines["anchors"],
                         device=torch.device("cpu"), **kwargs)


class TestSHAPExplainer:
    def test_one_value_per_sample_and_feature(self, model, baselines):
        x, _ = _inputs(7, seed=4)
        result = _explainer(model, baselines).explain(x.numpy(), n_samples=50)
        assert result.shap_values.shape == (7, N_INPUT) and np.isfinite(result.shap_values).all()
        assert result.base_values.shape == (7,) and result.output_name == "rv_residual"

    def test_default_names_cover_context_and_regime(self, model, baselines):
        from volregime.explain.shap_tabular import DEFAULT_FEATURE_NAMES, REGIME_FEATURE_NAMES
        result = _explainer(model, baselines).explain(_inputs(3, seed=4)[0].numpy(), n_samples=20)
        assert result.feature_names == DEFAULT_FEATURE_NAMES + REGIME_FEATURE_NAMES
        assert len(result.feature_names) == N_INPUT

    def test_a_wrong_number_of_names_is_refused(self, model, baselines):
        with pytest.raises(ValueError, match="feature names"):
            _explainer(model, baselines, feature_names=["a", "b"])

    def test_importance_is_sorted_and_keyed_by_name(self, model, baselines):
        explainer = _explainer(model, baselines)
        importance = explainer.mean_absolute_importance(explainer.explain(_inputs(6, seed=4)[0].numpy(), n_samples=50))
        values = list(importance.values())
        assert len(importance) == N_INPUT and values == sorted(values, reverse=True)

    def test_grouped_importance_adds_the_regime_columns_up(self, model, baselines):
        explainer = _explainer(model, baselines)
        result = explainer.explain(_inputs(6, seed=4)[0].numpy(), n_samples=50)
        grouped = explainer.grouped_importance(result)
        assert set(grouped) == set(result.feature_names[:N_CONTEXT]) | {"regime"}
        expected = float(np.abs(result.shap_values[:, N_CONTEXT:].sum(axis=1)).mean())
        assert grouped["regime"] == pytest.approx(expected)

    def test_a_seed_makes_the_values_repeatable(self, model, baselines):
        explainer = _explainer(model, baselines)
        x = _inputs(5, seed=4)[0].numpy()
        first = explainer.explain(x, n_samples=30, seed=11).shap_values
        assert np.array_equal(first, explainer.explain(x, n_samples=30, seed=11).shap_values)
        assert not np.array_equal(first, explainer.explain(x, n_samples=30, seed=12).shap_values)

    def test_to_shap_explanation(self, model, baselines):
        explainer = _explainer(model, baselines)
        result = explainer.explain(_inputs(4, seed=4)[0].numpy(), n_samples=20)
        explanation = explainer.to_shap_explanation(result)
        assert isinstance(explanation, shap.Explanation) and explanation.values.shape == (4, N_INPUT)
