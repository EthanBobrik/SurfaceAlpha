"""Tests for models/fusion.py."""

import torch
import pytest
from volregime.models.fusion import ConcatFusion, build_fusion

B = 4
SD, RD, CD = 16, 8, 8


class TestConcatFusion:
    @pytest.fixture
    def fusion(self):
        return ConcatFusion(surf_dim=SD, ret_dim=RD, ctx_dim=CD, hidden_dim=16, dropout=0.0)

    def test_output_shape(self, fusion):
        z = fusion(torch.randn(B, SD), torch.randn(B, RD), torch.randn(B, CD))
        assert z.shape == (B, 16)

    def test_output_dim_attr(self, fusion):
        assert fusion.output_dim == 16

    def test_gradient_flows(self, fusion):
        zs = torch.randn(B, SD, requires_grad=True)
        fusion(zs, torch.randn(B, RD), torch.randn(B, CD)).sum().backward()
        assert zs.grad is not None

    def test_different_inputs_differ(self, fusion):
        fusion.eval()
        zr, zc = torch.randn(1, RD), torch.randn(1, CD)
        with torch.no_grad():
            o1 = fusion(torch.randn(1, SD), zr, zc)
            o2 = fusion(torch.randn(1, SD), zr, zc)
        assert not torch.allclose(o1, o2)


class TestBuildFusion:
    def test_concat_mlp(self):
        cfg = {"fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0}}
        f = build_fusion(cfg, surf_dim=16, ret_dim=8, ctx_dim=8)
        assert isinstance(f, ConcatFusion)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown fusion method"):
            build_fusion({"fusion": {"method": "bad_method"}}, 16, 8, 8)

    def test_default_config_works(self):
        f = build_fusion({}, surf_dim=128, ret_dim=64, ctx_dim=32)
        z = f(torch.randn(2, 128), torch.randn(2, 64), torch.randn(2, 32))
        assert z.shape == (2, f.output_dim)
