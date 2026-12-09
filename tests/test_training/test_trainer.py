"""Tests for training/trainer.py — early stopping on the validation vol loss, warm-start handling."""

import pytest
import torch
import torch.nn as nn

from volregime.training.trainer import Trainer


class Shift(nn.Module):
    """Forecast = anchor + one learned constant; the tail probability is a second, unrelated parameter."""

    def __init__(self, shift=0.0):
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(float(shift)))
        self.tail_logit = nn.Parameter(torch.tensor(3.0))

    def forward(self, surface, returns, vol_history, market_state, anchors=None, regime=None):
        return {"rv_forecast": anchors[:, 0] + self.shift,
                "tail_prob": torch.sigmoid(self.tail_logit).expand(len(anchors))}


def _batches(n=64, offset=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    anchor = torch.randn(n, 1, generator=g)
    batch = {"surface": torch.zeros(n, 1), "returns": torch.zeros(n, 1), "vol_history": torch.zeros(n, 1),
             "market_state": torch.zeros(n, 1), "anchors": anchor, "target_regime": torch.zeros(n, dtype=torch.long),
             "target_rv": anchor[:, 0] + offset, "target_tail": torch.zeros(n)}
    return [batch]


def _cfg(**overrides):
    cfg = {"num_epochs": 4, "batch_size": 64, "gradient_clip_norm": 10.0,
           "optimizer": {"learning_rate": 0.05, "weight_decay": 0.0},
           "scheduler": {"name": "cosine", "warmup_epochs": 0},
           "early_stopping": {"enabled": True, "patience": 2, "min_delta": 0.0},
           "loss": {"vol": "qlike"}, "loss_weights": {"lambda_vol": 1.0, "lambda_tail": 0.1}}
    cfg.update(overrides)
    return {"training": cfg}


class TestTrainer:
    def test_validation_metric_is_the_vol_loss_alone(self, tmp_path):
        # perfect forecast, hopeless tail probability: the monitored loss must be ~0
        trainer = Trainer(_cfg(), Shift(0.0), _batches(), _batches(seed=1), output_dir=str(tmp_path))
        assert trainer._val_epoch() == pytest.approx(0.0, abs=1e-6)

    def test_training_lowers_the_validation_loss(self, tmp_path):
        model = Shift(0.0)
        trainer = Trainer(_cfg(num_epochs=30), model, _batches(offset=0.3), _batches(offset=0.3, seed=1),
                          output_dir=str(tmp_path))
        before = trainer._val_epoch()
        best = trainer.fit()
        assert best < before and model.shift.item() > 0.05
        assert trainer.ckpt_path.exists() and trainer.epochs_run >= 1

    def test_keep_initial_keeps_weights_that_training_cannot_improve(self, tmp_path):
        # validation wants shift = 0 (where the model starts), training pulls it away
        model = Shift(0.0)
        trainer = Trainer(_cfg(), model, _batches(offset=1.0), _batches(offset=0.0, seed=1), output_dir=str(tmp_path))
        best = trainer.fit(keep_initial=True)
        assert trainer.best_epoch == -1 and best == pytest.approx(0.0, abs=1e-6)
        assert model.shift.item() == pytest.approx(0.0, abs=1e-7)

    def test_without_keep_initial_the_best_trained_epoch_is_used(self, tmp_path):
        model = Shift(0.0)
        trainer = Trainer(_cfg(), model, _batches(offset=1.0), _batches(offset=0.0, seed=1), output_dir=str(tmp_path))
        trainer.fit()
        assert trainer.best_epoch >= 0 and model.shift.item() > 0.0

    def test_early_stopping_stops_after_patience_epochs(self, tmp_path):
        trainer = Trainer(_cfg(num_epochs=20), Shift(0.0), _batches(offset=1.0), _batches(offset=0.0, seed=1),
                          output_dir=str(tmp_path))
        trainer.fit(keep_initial=True)
        assert trainer.epochs_run == 2                                # patience

    def test_a_checkpoint_from_an_earlier_run_is_not_reloaded(self, tmp_path):
        stale = Trainer(_cfg(), Shift(9.0), _batches(), _batches(seed=1), output_dir=str(tmp_path))
        torch.save({"model_state_dict": Shift(9.0).state_dict(), "optimizer_state_dict": stale.optimizer.state_dict(),
                    "epoch": 0, "val_loss": -1.0}, stale.ckpt_path)
        model = Shift(0.0)
        Trainer(_cfg(), model, _batches(offset=0.3), _batches(offset=0.3, seed=1), output_dir=str(tmp_path)).fit()
        assert model.shift.item() < 1.0

    def test_overrides_replace_the_config(self, tmp_path):
        trainer = Trainer(_cfg(), Shift(), _batches(), _batches(), output_dir=str(tmp_path), fold_idx=3,
                          ckpt_name="best_seed7.pt", num_epochs=2, patience=1, learning_rate=0.001)
        assert trainer.num_epochs == 2 and trainer.patience == 1
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
        assert trainer.ckpt_path.name == "best_seed7.pt" and trainer.ckpt_path.parent.name == "fold_3"
