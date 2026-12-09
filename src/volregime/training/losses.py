"""
Loss for SurfaceAlphaModel.

    L = lambda_vol * L_vol + lambda_tail * L_tail

    L_vol:  QLIKE of the log-RV forecast (default), or Huber on log RV ("huber")
    L_tail: BCE(tail_prob, target_tail), positives up-weighted

QLIKE is the loss the forecasts are evaluated on. Up to V5 the model was trained on
Huber in logs, which under-predicts spikes exactly where QLIKE punishes most. The
regime cross-entropy and the routing-entropy terms are gone with the regime head:
the regime is an input now.

Config keys (cfg["training"]):
    loss.vol ("qlike" | "huber"), loss.qlike_linear_above, huber_delta,
    loss_weights.lambda_vol / lambda_tail, tail_pos_weight
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


def qlike_loss(pred_log_rv: torch.Tensor, target_log_rv: torch.Tensor,
               linear_above: float | None = 2.0) -> torch.Tensor:
    """
    Per-sample QLIKE of a log-vol forecast, shifted so that a perfect forecast scores 0:

        RV^2 / s^2 - log(RV^2 / s^2) - 1  =  exp(2d) - 2d - 1,    d = log RV - log s

    It is the same loss as evaluation.forecast_metrics.qlike up to a term that does not
    depend on the forecast. Above d = linear_above (realised vol e^linear_above times the
    forecast) the exponential is continued by its tangent, so a handful of crash days
    cannot blow the gradient up; None keeps the exact loss.
    """
    d = target_log_rv - pred_log_rv
    if linear_above is None:
        return torch.exp(2.0 * d) - 2.0 * d - 1.0
    capped = d.clamp(max=linear_above)
    growth = torch.exp(2.0 * capped) * (1.0 + 2.0 * (d - capped))    # tangent continuation above the cap
    return growth - 2.0 * d - 1.0


class SurfaceAlphaLoss(nn.Module):
    def __init__(self, cfg: dict):
        """Args:
            cfg: cfg["training"] (the training sub-config).
        """
        super().__init__()
        w = cfg.get('loss_weights', {})
        self.lambda_vol = float(w.get('lambda_vol', 1.0))
        self.lambda_tail = float(w.get('lambda_tail', 0.1))

        loss_cfg = cfg.get('loss', {})
        self.vol_loss = str(loss_cfg.get('vol', 'qlike'))
        if self.vol_loss not in ('qlike', 'huber'):
            raise ValueError(f"training.loss.vol must be 'qlike' or 'huber', got {self.vol_loss!r}")
        linear_above = loss_cfg.get('qlike_linear_above', 2.0)
        self.qlike_linear_above = None if linear_above is None else float(linear_above)
        self.huber = nn.HuberLoss(delta=float(cfg.get('huber_delta', 1.0)), reduction='mean')
        # pos_weight for tail BCE: upweights positives (~22% base rate → weight ≈ 2.0)
        self.tail_pos_weight = float(cfg.get('tail_pos_weight', 2.0))

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            outputs: SurfaceAlphaModel.forward() dict (uses rv_forecast, tail_prob)
            batch:   target_rv (B,), target_tail (B,)
        Returns:
            total_loss, {"vol", "tail", "total"} as floats
        """
        if self.vol_loss == 'qlike':
            l_vol = qlike_loss(outputs['rv_forecast'], batch['target_rv'], self.qlike_linear_above).mean()
        else:
            l_vol = self.huber(outputs['rv_forecast'], batch['target_rv'])

        t = batch['target_tail'].float()
        w = torch.where(t > 0.5, torch.full_like(t, self.tail_pos_weight), torch.ones_like(t))
        l_tail = F.binary_cross_entropy(outputs['tail_prob'], t, weight=w)

        total = self.lambda_vol * l_vol + self.lambda_tail * l_tail
        return total, {"vol": l_vol.item(), "tail": l_tail.item(), "total": total.item()}


class SingleTaskLoss(nn.Module):
    """Huber loss for deep_ts baselines (single scalar output, no aux heads)"""

    def __init__(self, huber_delta: float = 1.0):
        super().__init__()
        self.huber = nn.HuberLoss(delta=huber_delta, reduction='mean')

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.huber(pred, target)
