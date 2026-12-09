"""
Deep ensemble of one walk-forward fold.

WalkForwardOrchestrator trains one SurfaceAlphaModel per seed in every fold
(cfg["training"]["ensemble"]: enabled, num_members, seeds) and saves the average of
their forecasts. FoldEnsemble loads those members back for inference:

    outputs/checkpoints/fold_<k>/best.pt             first member
    outputs/checkpoints/fold_<k>/best_seed<seed>.pt  the others

Each checkpoint carries its own input standardisation and anchor forecast, so the
members take RAW inputs.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn

from ..models.full_model import SurfaceAlphaModel
from .trainer import pick_device

logger = logging.getLogger(__name__)

AVERAGED = ('rv_forecast', 'rv_anchor', 'rv_residual', 'tail_prob', 'gate_weights', 'regime_probs', 'expert_preds')


class MeanEnsemble(nn.Module):
    """
    The average of the members as one module, with a member's call signature and outputs.

    Unlike FoldEnsemble.predict it keeps the graph, so gradients reach the inputs: the
    attribution code (explain/) uses it to explain the forecast that was actually saved.
    """

    def __init__(self, members):
        super().__init__()
        members = list(members)
        if not members:
            raise ValueError("MeanEnsemble needs at least one member")
        self.members = nn.ModuleList(members)

    def forward(self, surface: torch.Tensor, returns: torch.Tensor, vol_history: torch.Tensor,
                market_state: torch.Tensor, anchors: torch.Tensor | None = None,
                regime: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        outputs = [member(surface, returns, vol_history, market_state, anchors=anchors, regime=regime)
                   for member in self.members]
        return {key: torch.stack([out[key] for out in outputs]).mean(dim=0) for key in AVERAGED}


class FoldEnsemble:
    """
    Usage:
        ensemble = FoldEnsemble(cfg, fold_idx=0, output_dir="runs/liquid_core_v6")
        ensemble.load_members()
        outputs = ensemble.predict(surface, returns, vol_history, market_state, anchors=anchors, regime=regime)
        # outputs["rv_forecast"]     = ensemble mean
        # outputs["rv_forecast_std"] = spread between the members
    """

    def __init__(self, cfg: dict, fold_idx: int = 0, output_dir: str | None = None,
                 device: str | torch.device | None = None):
        self.cfg = cfg
        self.fold_idx = fold_idx
        self.root = Path(output_dir) if output_dir else Path('.')
        self.device = torch.device(device) if device is not None else pick_device()
        self.members: list[nn.Module] = []

    def checkpoint_paths(self) -> list[Path]:
        """Member checkpoints of this fold: best.pt first, then best_seed*.pt in name order."""
        folder = self.root / 'outputs' / 'checkpoints' / f'fold_{self.fold_idx}'
        first = folder / 'best.pt'
        return ([first] if first.exists() else []) + sorted(folder.glob('best_seed*.pt'))

    def load_members(self) -> None:
        """Load every member checkpoint of this fold from disk."""
        self.members = []
        for path in self.checkpoint_paths():
            state = torch.load(path, map_location=self.device, weights_only=False)['model_state_dict']
            if not any(key.startswith('anchor.') for key in state):
                raise ValueError(
                    f"{path} was trained before V6 (it has no anchor forecast). "
                    "This code loads V6 checkpoints only: retrain the run, or check out the commit it was trained with."
                )
            model = SurfaceAlphaModel(self.cfg).to(self.device)
            model.load_state_dict(state)
            if not bool(model.anchor.fitted):
                raise ValueError(f"{path}: the anchor is not fitted, so the checkpoint is not a trained model.")
            model.eval()
            self.members.append(model)
        if not self.members:
            raise FileNotFoundError(f"No checkpoints for fold {self.fold_idx} under {self.root / 'outputs' / 'checkpoints'}")
        logger.info('Fold %d | Loaded %d ensemble members.', self.fold_idx, len(self.members))

    def as_module(self) -> MeanEnsemble:
        """The loaded members as one differentiable module (their average)."""
        if not self.members:
            raise RuntimeError("FoldEnsemble.as_module called before load_members()")
        return MeanEnsemble(self.members)

    @torch.no_grad()
    def predict(self, surface: torch.Tensor, returns: torch.Tensor, vol_history: torch.Tensor,
                market_state: torch.Tensor, anchors: torch.Tensor | None = None,
                regime: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Average of the members' outputs, plus rv_forecast_std (their spread)."""
        if not self.members:
            raise RuntimeError("FoldEnsemble.predict called before load_members()")
        inputs = [t.to(self.device) for t in (surface, returns, vol_history, market_state)]
        extra = {name: (t.to(self.device) if t is not None else None)
                 for name, t in (('anchors', anchors), ('regime', regime))}
        outputs = [member(*inputs, **extra) for member in self.members]
        result = {key: torch.stack([out[key] for out in outputs]).mean(dim=0) for key in AVERAGED}
        forecasts = torch.stack([out['rv_forecast'] for out in outputs])
        result['rv_forecast_std'] = forecasts.std(dim=0, unbiased=False)   # as in the saved rv_pred_std
        return result
