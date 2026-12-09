"""
Training loop for one walk-forward fold (one ensemble member).

Reads all hyperparameters from cfg["training"]:
    optimizer:     name, learning_rate, weight_decay, betas, eps
    scheduler:     name ("cosine"|"plateau"), cosine_t_max, cosine_eta_min,
                   plateau_factor, plateau_patience, warmup_epochs
    early_stopping: enabled, patience, min_delta
    gradient_clip_norm, num_epochs, batch_size

Early stopping watches the validation VOLATILITY loss only (up to V5 it watched the
sum of all task losses, so a better regime classifier could keep a worse forecast).

Supports:
    model_type="full"             → SurfaceAlphaModel (multi-task loss)
    model_type="deep_ts_baseline" → LSTM/GRU/TCN (returns only, single Huber loss)
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn
import wandb

from ..utils.io import save_checkpoint, load_checkpoint
from .losses import SurfaceAlphaLoss, SingleTaskLoss

logger = logging.getLogger(__name__)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class Trainer:
    def __init__(self, cfg: dict, model: nn.Module, train_loader, val_loader, fold_idx: int = 0,
                 output_dir: str | None = None, model_type: str = 'full', ckpt_name: str = 'best.pt',
                 num_epochs: int | None = None, patience: int | None = None, learning_rate: float | None = None):
        """
        Args:
            cfg:           full merged config dict from load_config()
            model:         nn.Module to train
            train_loader:  iterable of dict batches for the training split (TensorBatches or DataLoader)
            val_loader:    the same for the validation split
            fold_idx:      walk-forward fold index
            output_dir:    project root; checkpoints go under outputs/checkpoints/fold_<k>/
            model_type:    "full" | "deep_ts_baseline"
            ckpt_name:     checkpoint file name (one per ensemble member)
            num_epochs, patience, learning_rate: override the config (used for warm-started folds)
        """
        self.fold_idx = fold_idx
        self.model_type = model_type
        cfg_train = cfg.get('training', cfg)

        self.device = pick_device()
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # training config
        self.num_epochs = int(num_epochs if num_epochs is not None else cfg_train.get('num_epochs', 100))
        self.grad_clip = float(cfg_train.get('gradient_clip_norm', 1.0))

        es = cfg_train.get('early_stopping', {})
        self.use_es = bool(es.get('enabled', True))
        self.patience = int(patience if patience is not None else es.get('patience', 10))
        self.min_delta = float(es.get('min_delta', 1e-4))

        # optimizer
        opt = cfg_train.get('optimizer', {})
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(learning_rate if learning_rate is not None else opt.get('learning_rate', 3e-4)),
            weight_decay=float(opt.get('weight_decay', 0.01)),
            betas=tuple(opt.get('betas', [0.9, 0.999])),
            eps=float(opt.get('eps', 1e-8))
        )

        # scheduler
        sched = cfg_train.get('scheduler', {})
        self.warmup = int(sched.get('warmup_epochs', 3))
        sched_name = sched.get('name', 'cosine')
        if sched_name == 'cosine':
            t_max = sched.get('cosine_t_max') or max(self.num_epochs - self.warmup, 1)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=int(t_max),
                eta_min=float(sched.get('cosine_eta_min', 1e-6))
            )
        else:  # plateau
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, factor=float(sched.get('plateau_factor', 0.5)),
                patience=float(sched.get('plateau_patience', 5))
            )

        # loss
        if model_type == 'full':
            self.loss_fn = SurfaceAlphaLoss(cfg_train)
        else:
            self.loss_fn = SingleTaskLoss(float(cfg_train.get('huber_delta', 1.0)))

        # state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        self.epochs_run = 0

        # checkpoint
        root = Path(output_dir) if output_dir else Path('.')
        ckpt_dir = root / 'outputs' / 'checkpoints' / f'fold_{fold_idx}'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = ckpt_dir / ckpt_name

    def _to_device(self, batch: dict) -> dict:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }

    def _forward_and_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        if self.model_type == 'full':
            outputs = self.model(
                batch['surface'],
                batch['returns'],
                batch['vol_history'],
                batch['market_state'],
                anchors=batch.get('anchors'),
                regime=batch.get('target_regime'),
            )
            return self.loss_fn(outputs, batch)
        else:
            pred = self.model(batch['returns'])
            loss = self.loss_fn(pred, batch['target_rv'])
            return loss, {'total': loss.item(), 'vol': loss.item()}

    def _train_epoch(self) -> float:
        self.model.train()
        total, n = 0.0, 0
        for batch in self.train_loader:
            batch = self._to_device(batch)
            self.optimizer.zero_grad()
            loss, _ = self._forward_and_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            rows = len(batch['target_rv'])
            total += loss.item() * rows
            n += rows
        return total / max(n, 1)

    @torch.no_grad()
    def _val_epoch(self) -> float:
        """Mean validation VOLATILITY loss per sample (the early-stopping metric)."""
        self.model.eval()
        total, n = 0.0, 0
        for batch in self.val_loader:
            batch = self._to_device(batch)
            _, parts = self._forward_and_loss(batch)
            rows = len(batch['target_rv'])
            total += parts['vol'] * rows
            n += rows
        return total / max(n, 1)

    def _keep_if_best(self, val_loss: float, epoch: int) -> bool:
        if val_loss < (self.best_val_loss - self.min_delta):
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self.patience_counter = 0
            save_checkpoint(self.model, self.optimizer, epoch, val_loss, self.ckpt_path)
            return True
        return False

    def fit(self, keep_initial: bool = False) -> float:
        """
        Train until early stopping or num_epochs. Returns the best validation vol loss.

        keep_initial: also score the model BEFORE any training and keep it as the first
            candidate (epoch -1). Used for warm-started folds, where the incoming weights
            are an already-trained model that further training may not improve.
        """
        logger.info(
            "Fold %d | type=%s | device=%s | epochs=%d | patience=%d | lr=%.1e",
            self.fold_idx, self.model_type, self.device,
            self.num_epochs, self.patience, self.optimizer.param_groups[0]['lr'],
        )

        if self.ckpt_path.exists():
            self.ckpt_path.unlink()          # never reload a checkpoint left by an earlier run
        if keep_initial:
            initial = self._val_epoch()
            self._keep_if_best(initial, -1)
            logger.info("Fold %d | start | val=%.4f (incoming weights)", self.fold_idx, initial)

        for epoch in range(self.num_epochs):
            train_loss = self._train_epoch()
            val_loss = self._val_epoch()
            self.epochs_run = epoch + 1

            # LR schedule (hold during warmup)
            if epoch >= self.warmup:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            lr = self.optimizer.param_groups[0]['lr']

            if wandb.run is not None:
                wandb.log({
                    f"fold_{self.fold_idx}/train_loss": train_loss,
                    f"fold_{self.fold_idx}/val_loss": val_loss,
                    f"fold_{self.fold_idx}/lr": lr,
                    "epoch": epoch,
                })

            logger.info("Fold %d | E%3d | train=%.4f | val_vol=%.4f | lr=%.2e", self.fold_idx, epoch, train_loss, val_loss, lr)

            # Early stopping + checkpoint
            if not self._keep_if_best(val_loss, epoch) and self.use_es:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info(
                        "Fold %d | Early stop epoch=%d (best=%d val=%.4f)",
                        self.fold_idx, epoch, self.best_epoch, self.best_val_loss,
                    )
                    break

        # reload best weights
        if self.ckpt_path.exists():
            load_checkpoint(self.ckpt_path, self.model, self.optimizer)

        logger.info("Fold %d | Done. Best val=%.4f @ epoch %d",
                    self.fold_idx, self.best_val_loss, self.best_epoch)
        return self.best_val_loss
