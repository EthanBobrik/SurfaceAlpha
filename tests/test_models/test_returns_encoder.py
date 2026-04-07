"""Tests for models/returns_encoder.py."""

import torch
import pytest
from volregime.models.returns_encoder import (
    GRUReturnsEncoder,
    TransformerReturnsEncoder,
    build_returns_encoder,
)

B, L, F = 4, 60, 8


class TestGRUReturnsEncoder:
    @pytest.fixture
    def enc(self):
        return GRUReturnsEncoder(input_dim=F, hidden_dim=32, num_layers=2, dropout=0.0)

    def test_output_shape(self, enc):
        assert enc(torch.randn(B, L, F)).shape == (B, 32)

    def test_gradient_flows(self, enc):
        x = torch.randn(B, L, F, requires_grad=True)
        enc(x).sum().backward()
        assert x.grad is not None

    def test_eval_deterministic(self, enc):
        enc.eval()
        x = torch.randn(B, L, F)
        with torch.no_grad():
            assert torch.allclose(enc(x), enc(x))


class TestTransformerReturnsEncoder:
    @pytest.fixture
    def enc(self):
        return TransformerReturnsEncoder(
            input_dim=F, hidden_dim=32, num_layers=2,
            num_heads=4, ffn_dim=64, dropout=0.0, max_seq_len=64,
        )

    def test_output_shape(self, enc):
        assert enc(torch.randn(B, L, F)).shape == (B, 32)

    def test_gradient_flows(self, enc):
        x = torch.randn(B, L, F, requires_grad=True)
        enc(x).sum().backward()
        assert x.grad is not None

    def test_shorter_sequence(self, enc):
        enc.eval()
        with torch.no_grad():
            assert enc(torch.randn(B, 20, F)).shape == (B, 32)


class TestBuildReturnsEncoder:
    def test_gru_backbone(self):
        cfg = {"returns_encoder": {"backbone": "gru", "input_dim": 8,
                                    "hidden_dim": 32, "num_layers": 1, "dropout": 0.0}}
        enc = build_returns_encoder(cfg)
        assert isinstance(enc, GRUReturnsEncoder)
        assert enc(torch.randn(2, 60, 8)).shape == (2, 32)

    def test_transformer_backbone(self):
        cfg = {"returns_encoder": {"backbone": "transformer", "input_dim": 8,
                                    "hidden_dim": 32, "num_layers": 1, "dropout": 0.0}}
        enc = build_returns_encoder(cfg)
        assert isinstance(enc, TransformerReturnsEncoder)
        assert enc(torch.randn(2, 60, 8)).shape == (2, 32)

    def test_unknown_backbone_raises(self):
        with pytest.raises(ValueError, match="Unknown returns encoder"):
            build_returns_encoder({"returns_encoder": {"backbone": "rnn_invalid"}})

    def test_defaults(self):
        enc = build_returns_encoder({})
        assert enc(torch.randn(2, 60, 8)).shape[0] == 2
