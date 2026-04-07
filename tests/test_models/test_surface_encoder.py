"""Tests for models/surface_encoder.py."""

import torch
import pytest
from volregime.models.surface_encoder import PatchEmbedding, SurfaceEncoder

B = 2


class TestPatchEmbedding:
    def test_output_shape(self):
        pe = PatchEmbedding(6, 3, 4, 32, 12, 20)
        assert pe(torch.randn(B, 6, 12, 20)).shape == (B, 20, 32)

    def test_num_patches(self):
        assert PatchEmbedding(6, 3, 4, 64, 12, 20).num_patches == 20

    def test_gradient_flows(self):
        pe = PatchEmbedding(6, 3, 4, 32, 12, 20)
        x = torch.randn(B, 6, 12, 20, requires_grad=True)
        pe(x).sum().backward()
        assert x.grad is not None


@pytest.fixture(scope="module")
def encoder():
    return SurfaceEncoder(
        num_input_channels=6, patch_size_h=3, patch_size_w=4,
        embed_dim=16, num_heads=2, num_layers=2,
        mlp_ratio=2.0, dropout=0.0, grid_h=12, grid_w=20,
    )


class TestSurfaceEncoder:
    def test_output_shape(self, encoder):
        assert encoder(torch.randn(B, 6, 12, 20)).shape == (B, 16)

    def test_batch_independence(self, encoder):
        encoder.eval()
        x = torch.randn(4, 6, 12, 20)
        with torch.no_grad():
            assert torch.allclose(encoder(x)[0], encoder(x[:1])[0], atol=1e-5)

    def test_gradient_flows(self, encoder):
        x = torch.randn(B, 6, 12, 20, requires_grad=True)
        encoder(x).sum().backward()
        assert x.grad is not None

    def test_cls_token_shape(self, encoder):
        assert encoder.cls_token.shape == (1, 1, 16)

    def test_pos_embed_shape(self, encoder):
        # 1 CLS + 20 patches = 21 tokens
        assert encoder.pos_embed.shape == (1, 21, 16)

    def test_eval_deterministic(self, encoder):
        encoder.eval()
        x = torch.randn(B, 6, 12, 20)
        with torch.no_grad():
            assert torch.allclose(encoder(x), encoder(x))

    def test_different_inputs_differ(self, encoder):
        encoder.eval()
        with torch.no_grad():
            z1 = encoder(torch.randn(1, 6, 12, 20))
            z2 = encoder(torch.randn(1, 6, 12, 20))
        assert not torch.allclose(z1, z2)
