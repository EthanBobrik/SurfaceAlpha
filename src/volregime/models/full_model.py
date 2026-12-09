"""
SurfaceAlphaModel — assembles all sub-modules into one nn.Module.

    log RV forecast = anchor (HAR + implied vol, fixed) + correction (the network)

Forward inputs:
    surface:      (batch, 6, 12, 20)
    returns:      (batch, 60, 6)
    vol_history:  (batch, 11)   may contain NaN
    market_state: (batch, 5)
    anchors:      (batch, 8)    optional; trailing RV terms and surface factors for the anchor forecast
    regime:       (batch,)      optional; the rule-based regime of the sample date (known, not predicted)
All inputs are RAW values; the model standardises them itself (input_scaler).
Without anchors the forecast is the correction alone; without a regime the experts are
weighted equally.

Forward outputs (dict):
    rv_forecast   (batch,)     log(RV) forecast: anchor + correction
    rv_anchor     (batch,)     the anchor forecast alone
    rv_residual   (batch,)     the network's correction
    tail_prob     (batch,)     P(tail event)
    gate_weights  (batch, 6)   expert weights from the regime
    regime_probs  (batch, 6)   the same weights (name kept for the explain / gating code)
    expert_preds  (batch, 6)   per-expert log(RV) forecasts (anchor + that expert's correction)
"""

import torch
import torch.nn as nn

from .anchor import AnchorForecast
from .input_scaler import InputScaler
from .surface_encoder import SurfaceEncoder
from .returns_encoder import build_returns_encoder
from .context_encoder import ContextEncoder
from .fusion import build_fusion
from .output_heads import TailRiskHead
from .regime_moe import RegimeGate, RegimeMoE


class SurfaceAlphaModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        # accept both full config dict and model-only sub-dict
        mcfg = config.get('model', config)

        surf_cfg = mcfg.get('surface_encoder', {})
        ret_cfg = mcfg.get('returns_encoder', {})
        ctx_cfg = mcfg.get('context_encoder', {})
        heads_cfg = mcfg.get('output_heads', {})
        moe_cfg = mcfg.get('regime_moe', {})
        anchor_cfg = mcfg.get('anchor', {})

        num_regimes = moe_cfg.get('num_regimes', heads_cfg.get('regime_head', {}).get('num_regimes', 6))
        num_experts = moe_cfg.get('num_experts', num_regimes)

        # fixed standardisation of the raw inputs; fit on the training fold before training
        self.input_scaler = InputScaler(
            surface_channels=surf_cfg.get('num_input_channels', 6),
            returns_dim=ret_cfg.get('input_dim', 6),
            vol_history_dim=ctx_cfg.get("vol_history_dim", 11),
            macro_dim=ctx_cfg.get("macro_dim", 3),
            clip=mcfg.get('input_scaler', {}).get('clip', 6.0),
        )

        # fixed linear benchmark the network corrects; fit on the training fold before training
        self.anchor = AnchorForecast(
            n_features=anchor_cfg.get('n_features', 8),
            qlike_level=anchor_cfg.get('qlike_level', True),
        )

        # encoders
        self.surface_encoder = SurfaceEncoder(
            num_input_channels=surf_cfg.get('num_input_channels', 6),
            patch_size_h=surf_cfg.get("patch_size_h", 3),
            patch_size_w=surf_cfg.get("patch_size_w", 4),
            embed_dim=surf_cfg.get("embed_dim", 128),
            num_heads=surf_cfg.get("num_heads", 4),
            num_layers=surf_cfg.get("num_layers", 4),
            mlp_ratio=surf_cfg.get("mlp_ratio", 4.0),
            dropout=surf_cfg.get("dropout", 0.1),
            grid_h=12, grid_w=20,
        )
        surf_dim = surf_cfg.get('embed_dim', 128)

        self.returns_encoder = build_returns_encoder(mcfg)
        ret_dim = ret_cfg.get('hidden_dim', 64)

        self.context_encoder = ContextEncoder(
            vol_history_dim=ctx_cfg.get("vol_history_dim", 11),
            macro_dim=ctx_cfg.get("macro_dim", 3),
            vol_hidden_dim=ctx_cfg.get("vol_hidden_dim", 64),
            macro_hidden_dim=ctx_cfg.get("macro_hidden_dim", 16),
            output_dim=ctx_cfg.get("output_dim", 32),
            dropout=ctx_cfg.get("dropout", 0.2),
        )
        ctx_dim = self.context_encoder.output_dim

        # fusion
        self.fusion = build_fusion(mcfg, surf_dim=surf_dim, ret_dim=ret_dim, ctx_dim=ctx_dim)
        fusion_dim = self.fusion.output_dim

        # tail-risk head. Redundant since V6: on the development folds it ranks tail events worse than
        # the vol forecast itself (scripts/tail_head_check.py) and the overlay does not use it.
        # It stays so that saved checkpoints load.
        tail_h = heads_cfg.get('tail_head', {})
        self.tail_head = TailRiskHead(fusion_dim, tail_h.get('hidden_dim', 32), tail_h.get('num_layers', 2))

        # mixture of experts, routed by the known regime
        self.regime_gate = RegimeGate(num_regimes, num_experts, moe_cfg.get('init_own_weight', 0.75))
        self.regime_moe = RegimeMoE(
            in_dim=fusion_dim,
            num_experts=num_experts,
            expert_hidden_dim=moe_cfg.get('expert_hidden_dim', 32),
            expert_num_layers=moe_cfg.get('expert_num_layers', 2),
            zero_init=moe_cfg.get('zero_init', True),
        )

    def forward(self, surface: torch.Tensor, returns: torch.Tensor, vol_history: torch.Tensor,
                market_state: torch.Tensor, anchors: torch.Tensor | None = None,
                regime: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        surface, returns, vol_history, market_state = self.input_scaler(surface, returns, vol_history, market_state)
        z_surf = self.surface_encoder(surface)
        z_ret = self.returns_encoder(returns)
        z_ctx = self.context_encoder(vol_history, market_state)

        z = self.fusion(z_surf, z_ret, z_ctx)

        gate_weights = self.regime_gate(regime, z.shape[0])
        tail_prob = self.tail_head(z)
        residual, expert_residuals = self.regime_moe(z, gate_weights)
        anchor = self.anchor(anchors) if anchors is not None else torch.zeros_like(residual)

        return {
            "rv_forecast": anchor + residual,
            "rv_anchor": anchor,
            "rv_residual": residual,
            "tail_prob": tail_prob,
            "gate_weights": gate_weights,
            "regime_probs": gate_weights,
            "expert_preds": anchor.unsqueeze(1) + expert_residuals,
        }

    def count_parameters(self) -> dict[str, int]:
        modules = {
            "surface_encoder": self.surface_encoder,
            "returns_encoder": self.returns_encoder,
            "context_encoder": self.context_encoder,
            "fusion":          self.fusion,
            "tail_head":       self.tail_head,
            "regime_gate":     self.regime_gate,
            "regime_moe":      self.regime_moe,
        }
        counts = {n: sum(p.numel() for p in m.parameters())
                  for n, m in modules.items()}
        counts["total"] = sum(counts.values())
        return counts


def sync_model_dims(cfg: dict, sample: dict) -> dict[str, tuple[int, int]]:
    """
    Set the model's input sizes in cfg["model"] from one dataset sample, in place.

    The sizes follow from how the data was built (which market-state features are on,
    how many surface channels), so they are read off a sample, not trusted from the config.
    Returns the settings whose configured value disagreed: {"section.key": (configured, observed)}.
    """
    model_cfg = cfg.setdefault("model", {})
    observed = {
        ("returns_encoder", "input_dim"): int(sample["returns"].shape[-1]),
        ("context_encoder", "vol_history_dim"): int(sample["vol_history"].numel()),
        ("context_encoder", "macro_dim"): int(sample["market_state"].numel()),
        ("surface_encoder", "num_input_channels"): int(sample["surface"].shape[0]),
        ("anchor", "n_features"): int(sample["anchors"].numel()),
    }
    changed = {}
    for (section, key), value in observed.items():
        section_cfg = model_cfg.setdefault(section, {})
        if key in section_cfg and int(section_cfg[key]) != value:
            changed[f"{section}.{key}"] = (int(section_cfg[key]), value)
        section_cfg[key] = value
    return changed
