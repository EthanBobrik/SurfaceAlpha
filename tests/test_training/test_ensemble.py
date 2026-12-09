"""Tests for training/ensemble.py — the members' average as one differentiable module."""

import pytest
import torch

from volregime.models.full_model import SurfaceAlphaModel
from volregime.training.ensemble import MeanEnsemble

CFG = {
    "model": {
        "surface_encoder": {"embed_dim": 16, "num_heads": 2, "num_layers": 1, "mlp_ratio": 2.0, "dropout": 0.0},
        "returns_encoder": {"backbone": "gru", "input_dim": 8, "hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
        "context_encoder": {"vol_history_dim": 11, "macro_dim": 5, "vol_hidden_dim": 16,
                            "macro_hidden_dim": 8, "output_dim": 8, "dropout": 0.0},
        "fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
        "output_heads": {"tail_head": {"hidden_dim": 8, "num_layers": 1}},
        # experts start at zero by default, which would make every member identical here
        "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1, "zero_init": False},
    }
}
B = 3


def _members(n):
    members = []
    for seed in range(n):
        torch.manual_seed(seed)
        members.append(SurfaceAlphaModel(CFG).eval())
    return members


@pytest.fixture()
def inputs():
    torch.manual_seed(10)
    return dict(surface=torch.randn(B, 6, 12, 20), returns=torch.randn(B, 60, 8),
                vol_history=torch.randn(B, 11), market_state=torch.randn(B, 5),
                anchors=torch.randn(B, 8), regime=torch.tensor([0, 2, 5]))


def test_outputs_are_the_mean_of_the_members(inputs):
    members = _members(3)
    out = MeanEnsemble(members)(**inputs)
    for key in ("rv_forecast", "rv_residual", "tail_prob", "expert_preds"):
        expected = torch.stack([m(**inputs)[key] for m in members]).mean(dim=0)
        assert torch.allclose(out[key], expected, atol=1e-6), key


def test_one_member_is_that_member(inputs):
    member = _members(1)[0]
    assert torch.equal(MeanEnsemble([member])(**inputs)["rv_residual"], member(**inputs)["rv_residual"])


def test_gradients_flow_to_the_inputs(inputs):
    surface = inputs["surface"].clone().requires_grad_(True)
    MeanEnsemble(_members(2))(**{**inputs, "surface": surface})["rv_residual"].sum().backward()
    assert surface.grad is not None and surface.grad.abs().sum() > 0


def test_an_empty_ensemble_is_refused():
    with pytest.raises(ValueError, match="at least one member"):
        MeanEnsemble([])


class TestFoldEnsembleLoading:
    def _save(self, folder, state_dict, name="best.pt"):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": state_dict, "epoch": 0, "val_loss": 0.0}, folder / name)

    def _fitted_member(self, seed=0):
        import numpy as np
        torch.manual_seed(seed)
        member = SurfaceAlphaModel(CFG).eval()
        rng = np.random.default_rng(0)
        anchors = rng.normal(size=(300, 8)).astype(np.float32)
        member.anchor.fit(anchors, anchors[:, :5].sum(axis=1).astype(np.float32))
        return member

    def test_members_load_on_the_requested_device(self, tmp_path):
        from volregime.training.ensemble import FoldEnsemble
        folder = tmp_path / "outputs" / "checkpoints" / "fold_3"
        self._save(folder, self._fitted_member(0).state_dict())
        self._save(folder, self._fitted_member(1).state_dict(), "best_seed123.pt")
        ensemble = FoldEnsemble(CFG, fold_idx=3, output_dir=str(tmp_path), device="cpu")
        ensemble.load_members()
        assert len(ensemble.members) == 2
        assert all(p.device.type == "cpu" for m in ensemble.members for p in m.parameters())

    def test_a_checkpoint_from_before_v6_is_refused(self, tmp_path):
        from volregime.training.ensemble import FoldEnsemble
        old = {k: v for k, v in self._fitted_member().state_dict().items() if not k.startswith(("anchor.", "regime_gate."))}
        self._save(tmp_path / "outputs" / "checkpoints" / "fold_0", old)
        ensemble = FoldEnsemble(CFG, fold_idx=0, output_dir=str(tmp_path), device="cpu")
        with pytest.raises(ValueError, match="before V6"):
            ensemble.load_members()

    def test_an_unfitted_anchor_is_refused(self, tmp_path):
        from volregime.training.ensemble import FoldEnsemble
        torch.manual_seed(0)
        self._save(tmp_path / "outputs" / "checkpoints" / "fold_0", SurfaceAlphaModel(CFG).state_dict())
        ensemble = FoldEnsemble(CFG, fold_idx=0, output_dir=str(tmp_path), device="cpu")
        with pytest.raises(ValueError, match="anchor is not fitted"):
            ensemble.load_members()
