"""Tests for the training-fold input standardisation inside the model."""

import numpy as np
import pytest
import torch

from volregime.models.context_encoder import ContextEncoder
from volregime.models.full_model import SurfaceAlphaModel
from volregime.models.input_scaler import InputScaler


@pytest.fixture
def model_config():
    """A small model with the real input sizes (6 returns features, 11 + 6 context features)."""
    return {
        "model": {
            "surface_encoder": {"num_input_channels": 6, "patch_size_h": 3, "patch_size_w": 4, "embed_dim": 16,
                                "num_heads": 2, "num_layers": 1, "mlp_ratio": 2.0, "dropout": 0.0},
            "returns_encoder": {"backbone": "gru", "input_dim": 6, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
            "context_encoder": {"vol_history_dim": 11, "macro_dim": 6, "vol_hidden_dim": 16,
                                "macro_hidden_dim": 8, "output_dim": 8, "dropout": 0.0},
            "fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
            "output_heads": {
                "vol_head": {"hidden_dim": 16, "num_layers": 1},
                "tail_head": {"hidden_dim": 16, "num_layers": 1},
                "regime_head": {"num_regimes": 6, "hidden_dim": 16, "num_layers": 1},
            },
            "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1},
        }
    }


def _raw_inputs(n=200, seed=0):
    """Raw-valued inputs with the scales the real data has."""
    rng = np.random.default_rng(seed)
    surface = np.zeros((n, 6, 12, 20), dtype=np.float32)
    surface[:, 0] = rng.lognormal(np.log(0.25), 0.4, (n, 12, 20))     # iv
    surface[:, 1] = rng.uniform(0.0, 0.5, (n, 12, 20))                # spread_norm
    surface[:, 2] = rng.integers(0, 2, (n, 12, 20))                   # obs_mask (0/1)
    surface[:, 4] = rng.uniform(-1.0, 1.0, (n, 12, 20))               # delta
    surface[:, 5] = rng.uniform(0.0, 80.0, (n, 12, 20))               # vega
    returns = rng.normal(0.0, 0.02, (n, 60, 6)).astype(np.float32)
    returns[:, :, 4] = rng.integers(0, 2, (n, 60))                    # jump flag (0/1)
    vol_history = rng.normal(0.0, 1.0, (n, 11)).astype(np.float32)
    vol_history[:, 7:] = rng.uniform(0, 252, (n, 4))                  # days since extremes
    vol_history[::10, 0] = np.nan
    market_state = rng.normal(0.0, 0.01, (n, 6)).astype(np.float32)
    market_state[:, 0] = rng.lognormal(np.log(18.0), 0.35, n)         # vix
    return surface, returns, vol_history, market_state


def _tensors(arrays):
    return tuple(torch.from_numpy(a) for a in arrays)


class TestInputScaler:
    def test_identity_before_fit(self):
        raw = _tensors(_raw_inputs(8))
        out = InputScaler()(*raw)
        for a, b in zip(raw, out):
            assert a is b

    def test_training_data_is_standardised(self):
        arrays = _raw_inputs()
        scaler = InputScaler()
        scaler.fit(*arrays)
        surface, returns, vol_history, market_state = scaler(*_tensors(arrays))

        for c in (0, 1, 4, 5):
            assert abs(float(surface[:, c].mean())) < 1e-3
            assert float(surface[:, c].std()) == pytest.approx(1.0, abs=1e-2)
        for f in (0, 1, 2, 3, 5):
            assert abs(float(returns[:, :, f].mean())) < 1e-3
            assert float(returns[:, :, f].std()) == pytest.approx(1.0, abs=1e-2)
        assert float(market_state.mean(dim=0).abs().max()) < 1e-3
        assert torch.allclose(market_state.std(dim=0), torch.ones(6), atol=1e-2)
        assert float(vol_history[:, 7:].abs().max()) < 5.0            # days-since features are no longer 0..252

    def test_binary_and_constant_features_are_untouched(self):
        arrays = _raw_inputs()
        scaler = InputScaler()
        scaler.fit(*arrays)
        surface, returns, _, _ = scaler(*_tensors(arrays))
        assert torch.equal(surface[:, 2], torch.from_numpy(arrays[0][:, 2]))      # obs_mask
        assert torch.equal(surface[:, 3], torch.zeros_like(surface[:, 3]))        # staleness (constant 0)
        assert torch.equal(returns[:, :, 4], torch.from_numpy(arrays[1][:, :, 4]))  # jump flag

    def test_logs_are_used_for_iv_and_vix_only(self):
        scaler = InputScaler()
        scaler.fit(*_raw_inputs())
        assert scaler.surface_log.tolist() == [True, False, False, False, False, False]
        assert scaler.market_state_log.tolist() == [True, False, False, False, False, False]
        assert not scaler.returns_log.any() and not scaler.vol_history_log.any()

    def test_log_is_skipped_when_values_are_not_positive(self):
        surface, returns, vol_history, market_state = _raw_inputs()
        market_state[:, 0] = np.random.default_rng(1).normal(0.0, 0.01, len(market_state))   # not a VIX level
        scaler = InputScaler()
        scaler.fit(surface, returns, vol_history, market_state)
        assert not scaler.market_state_log.any()
        out = scaler(*_tensors((surface, returns, vol_history, market_state)))[3]
        assert torch.isfinite(out).all() and float(out[:, 0].std()) == pytest.approx(1.0, abs=1e-2)

    def test_missing_values_become_the_training_mean(self):
        arrays = _raw_inputs()
        scaler = InputScaler()
        scaler.fit(*arrays)
        vol_history = scaler(*_tensors(arrays))[2]
        assert torch.isfinite(vol_history).all()
        assert torch.equal(vol_history[::10, 0], torch.zeros(len(vol_history[::10])))

    def test_neutral_values_are_the_raw_values_that_scale_to_zero(self):
        """What a missing value stands for, in raw units (the explain code fills holes with it)."""
        scaler = InputScaler()
        rng = np.random.default_rng(0)
        vol_history = rng.normal(3.0, 2.0, size=(500, 11)).astype(np.float32)
        market_state = np.abs(rng.normal(20.0, 5.0, size=(500, 6))).astype(np.float32) + 1.0
        scaler.fit(rng.normal(size=(500, 6, 12, 20)).astype(np.float32), rng.normal(size=(500, 60, 6)).astype(np.float32),
                   vol_history, market_state)
        neutral_vh, neutral_ms = scaler.neutral("vol_history"), scaler.neutral("market_state")
        assert np.allclose(neutral_vh, vol_history.mean(axis=0), atol=1e-4)
        assert neutral_ms[0] == pytest.approx(np.exp(np.log(market_state[:, 0]).mean()), rel=1e-4)   # VIX is scaled in logs
        _, _, z_vh, z_ms = scaler(torch.zeros(1, 6, 12, 20), torch.zeros(1, 60, 6), neutral_vh[None], neutral_ms[None])
        assert torch.allclose(z_vh, torch.zeros_like(z_vh), atol=1e-5) and torch.allclose(z_ms, torch.zeros_like(z_ms), atol=1e-5)

    def test_vix_level_survives(self):
        """VIX 12 and VIX 80 must be far apart after scaling (they were not under LayerNorm)."""
        arrays = _raw_inputs()
        scaler = InputScaler()
        scaler.fit(*arrays)
        surface, returns, vol_history, market_state = _tensors(tuple(a[:2].copy() for a in arrays))
        market_state[0, 0], market_state[1, 0] = 12.0, 80.0
        scaled = scaler(surface, returns, vol_history, market_state)[3]
        assert float(scaled[1, 0] - scaled[0, 0]) > 3.0

    def test_far_out_of_sample_values_are_bounded(self):
        """A rate that was ~0 in training and 5% later must not reach the network as +14 sigma."""
        arrays = _raw_inputs()
        scaler = InputScaler(clip=6.0)
        scaler.fit(*arrays)
        surface, returns, vol_history, market_state = _tensors(tuple(a[:2].copy() for a in arrays))
        market_state[0, 2] = 0.5                     # trained on values around 0 +/- 0.01
        scaled = scaler(surface, returns, vol_history, market_state)[3]
        assert float(scaled[0, 2]) == 6.0
        unbounded = InputScaler(clip=None)
        unbounded.fit(*arrays)
        assert float(unbounded(surface, returns, vol_history, market_state)[3][0, 2]) > 20.0

    def test_statistics_travel_with_the_checkpoint(self):
        arrays = _raw_inputs()
        fitted = InputScaler()
        fitted.fit(*arrays)
        restored = InputScaler()
        restored.load_state_dict(fitted.state_dict())
        assert bool(restored.fitted)
        for a, b in zip(fitted(*_tensors(arrays)), restored(*_tensors(arrays))):
            assert torch.equal(a, b)

    def test_statistics_use_only_the_arrays_given(self):
        """Fitting on the first half must not depend on the second half."""
        arrays = _raw_inputs()
        half = tuple(a[:100] for a in arrays)
        changed = tuple(np.concatenate([a[:100], a[100:] * 3.0]) for a in arrays)
        a, b = InputScaler(), InputScaler()
        a.fit(*half)
        b.fit(*tuple(x[:100] for x in changed))
        for key, value in a.state_dict().items():
            assert torch.equal(value, b.state_dict()[key])


class TestModelWithScaler:
    def test_forward_on_raw_inputs_after_fit(self, model_config):
        arrays = _raw_inputs(64)
        model = SurfaceAlphaModel(model_config).eval()
        model.input_scaler.fit(*arrays)
        with torch.no_grad():
            out = model(*_tensors(tuple(a[:8] for a in arrays)))
        assert out["rv_forecast"].shape == (8,)
        assert all(torch.isfinite(v).all() for v in out.values())

    def test_scaler_has_no_trainable_parameters(self, model_config):
        model = SurfaceAlphaModel(model_config)
        assert sum(p.numel() for p in model.input_scaler.parameters()) == 0
        assert "input_scaler.surface_mean" in model.state_dict()


def test_context_encoder_has_no_input_layernorm():
    encoder = ContextEncoder(vol_history_dim=11, macro_dim=6)
    assert isinstance(encoder.vol_mlp[0], torch.nn.Linear)
    assert isinstance(encoder.macro_mlp[0], torch.nn.Linear)
