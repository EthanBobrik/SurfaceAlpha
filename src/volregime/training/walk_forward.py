"""
Walk-forward cross-validation orchestrator.

Computes fold boundaries from trading-day arrays (not calendar days), then for
each fold:
    1. Slices train/val/test subsets from the master SurfaceAlphaDataset
    2. Moves them to the device as tensors (training.batches.TensorBatches)
    3. For every ensemble seed: builds a SurfaceAlphaModel (warm-started from the
       previous fold's weights when training.warm_start is on), fits its input
       standardisation and its anchor forecast on the training split, trains it
    4. Averages the members' test forecasts and saves per-fold predictions
    5. Optionally fits and evaluates all baselines on the same fold

Fold structure (window sizes in trading days):
    [train][embargo][validation][gap][test]
    Each fold advances the test window by step_days.

The target at t is realised vol over t+1 .. t+21, so the labels of the last 21
training days are only known 21 days later. embargo_days and val_test_gap_days are
both set to the forecast horizon: no training label overlaps the validation window,
and no validation label (used for early stopping) overlaps the test window.

Config keys (cfg["training"]["walk_forward"]):
    num_folds, train_window_days, val_window_days, test_window_days,
    mode ("expanding"|"rolling"), embargo_days, val_test_gap_days, step_days, first_test_date
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models.full_model import SurfaceAlphaModel
from ..utils.io import save_checkpoint, load_checkpoint
from ..utils.reproductibility import set_seed
from .batches import TensorBatches
from .losses import SingleTaskLoss
from .trainer import Trainer, pick_device
from torch.utils.data import TensorDataset, DataLoader as _DL

logger = logging.getLogger(__name__)

import wandb

SCALED_INPUTS = ('surface', 'returns', 'vol_history', 'market_state')

@dataclass
class FoldSpec:
    """Date boundries for one walk-forward fold"""
    fold_idx:      int
    train_start:   str   # "YYYY-MM-DD"
    train_end:     str
    embargo_start: str
    embargo_end:   str
    val_start:     str
    val_end:       str
    test_start:    str
    test_end:      str

class WalkForwardOrchestrator:
    def __init__(self, cfg: dict, dataset, output_dir: str | None = None):
        """
        Args:
            cfg: full merged config dict from load_config()
            dataset: SurfaceAlphaDataset over the full date range
            output_dir: project root directory
        """
        self.cfg = cfg
        self.dataset = dataset
        self.cfg_train = cfg.get('training',{})
        self.root = Path(output_dir) if output_dir else Path('.')
        (self.root / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
        (self.root / "outputs" / "checkpoints").mkdir(parents=True, exist_ok=True)
        self._boosting_cache = None

    def compute_fold_specs(self) -> list[FoldSpec]:
        """
        Compute fold date boundaries from the dataset's available trading dates.

        Returns:
            list of FoldSpec, one per fold (may be fewer than num_folds if
            the dataset does not cover the full time range).
        """
        dates = self.dataset.get_dates()
        n = len(dates)

        wf = self.cfg_train.get('walk_forward', {})
        train_w = int(wf.get('train_window_days', 756))
        val_w = int(wf.get('val_window_days', 63))
        test_w = int(wf.get('test_window_days', 63))
        embargo = int(wf.get('embargo_days', 5))
        step = int(wf.get('step_days', 63))
        num_folds = int(wf.get('num_folds', 8))
        mode = wf.get('mode', 'expanding')
        gap = int(wf.get('val_test_gap_days', 0))     # days left out between validation and test

        base = train_w + embargo + val_w + gap

        # Optional: pin the first test day to a calendar date. Without it the test windows are
        # counted from the first date in the data, so adding older history would silently move
        # every test window earlier. With it, extra history only makes the training set longer.
        first_test_date = wf.get('first_test_date')
        if first_test_date:
            pinned = int(np.searchsorted(np.array(dates, dtype='datetime64[D]'), np.datetime64(str(first_test_date))))
            if pinned < base:
                raise ValueError(
                    f"walk_forward.first_test_date={first_test_date} leaves {pinned} trading days of history; "
                    f"train + embargo + validation + gap need {base}."
                )
            base = pinned

        specs = []
        for k in range(num_folds):
            test_start_idx = base + k * step
            test_end_idx = test_start_idx + test_w -1

            if test_end_idx >= n:
                logger.warning(
                    'Fold %d: test end index %d exceeds dataset length %d - skipping.', k, test_end_idx, n
                )
                break

            val_end_idx = test_start_idx - gap - 1
            val_start_idx = val_end_idx - val_w + 1
            embargo_end_idx = val_start_idx - 1
            emb_start_idx = embargo_end_idx - embargo + 1
            train_end_idx = emb_start_idx - 1

            if mode == 'expanding':
                train_start_idx = 0
            else: # rolling
                train_start_idx = max(0, train_end_idx - train_w + 1)

            specs.append(FoldSpec(
                fold_idx= k,
                train_start= str(dates[train_start_idx]),
                train_end= str(dates[train_end_idx]),
                embargo_start= str(dates[emb_start_idx]),
                embargo_end= str(dates[embargo_end_idx]),
                val_start= str(dates[val_start_idx]),
                val_end = str(dates[val_end_idx]),
                test_start= str(dates[test_start_idx]),
                test_end= str(dates[test_end_idx])
            ))  
        return specs

    def saved_predictions(self, start_fold: int = 0, end_fold: int | None = None) -> list[Path]:
        """
        Prediction files already in the output folder for the folds run(start_fold, end_fold)
        would produce. A run that must happen once (the holdout) checks this is empty first.
        """
        folds = [s.fold_idx for s in self.compute_fold_specs()
                 if s.fold_idx >= start_fold and (end_fold is None or s.fold_idx < end_fold)]
        paths = (self.root / 'outputs' / 'predictions' / f'fold_{k}_test_preds.parquet' for k in folds)
        return [p for p in paths if p.exists()]

    def _collect_baseline_data(self, dataset) -> dict:
        """Extract flat arrays from a dataset for baseline models.

        Returns dict with keys:
            trailing_log_rv  (N,)  — log(rv_21) at last timestep, same space as target_rv
            forward_rv       (N,)  — target_rv (log-space)
            log_returns      (N,)  — last-day log return (for GARCH series)
            returns_tensors  (N, L, F) — full returns feature tensor (for boosting)
            surfaces         (N, C, H, W)
            vol_histories    (N, vh_dim)
            market_states    (N, ms_dim)
            anchors          (N, 8) per-symbol trailing RV terms and surface factors
            dates, symbols   lists of str
        """
        returns = dataset.arrays('returns')   # (N, L, F): [log_ret, rv5, rv10, rv21, jump, beta]
        return {
            'trailing_log_rv': np.log(np.maximum(returns[:, -1, 3], 1e-10)).astype(np.float32),
            'forward_rv': dataset.arrays('targets')[:, 0].astype(np.float32),
            'log_returns': returns[:, -1, 0].astype(np.float32),
            'returns_tensors': returns,
            'surfaces': dataset.arrays('surface'),
            'vol_histories': dataset.arrays('vol_history'),
            'market_states': dataset.arrays('market_state'),
            'anchors': dataset.arrays('anchors'),
            'dates': dataset.index['date'].astype(str).tolist(),
            'symbols': dataset.index['symbol'].astype(str).tolist(),
        }

    def _deep_ts_settings(self) -> dict:
        """Training budget of the deep_ts baselines (training.baselines.deep_ts_training).

        Kept apart from the main model's settings. Those suit a network that starts at
        the anchor forecast; with them the LSTM got too few steps to reach even the
        level of the target.
        """
        s = self.cfg_train.get('baselines', {}).get('deep_ts_training') or {}
        return {
            'learning_rate': float(s.get('learning_rate', 3e-4)),
            'weight_decay': float(s.get('weight_decay', 0.01)),
            'batch_size': int(s.get('batch_size', 256)),
            'num_epochs': int(s.get('num_epochs', 100)),
            'patience': int(s.get('patience', 10)),
            'min_delta': float(s.get('min_delta', 1e-4)),
        }

    def _train_deep_ts(
        self,
        model: "torch.nn.Module",
        name: str,
        train_returns: np.ndarray,
        train_targets: np.ndarray,
        fold_idx: int,
        device: "torch.device",
    ) -> None:
        """Train a deep_ts baseline model in-place using an inline loop.

        Saves best checkpoint to outputs/checkpoints/baselines/fold_{fold_idx}/{name}/best.pt
        and reloads best weights at the end. Does NOT use Trainer to avoid checkpoint
        path collision with the main SurfaceAlphaModel.
        """

        split = int(0.8 * len(train_returns))
        X_tr  = torch.from_numpy(train_returns[:split]).float()
        y_tr  = torch.from_numpy(train_targets[:split]).float()
        X_val = torch.from_numpy(train_returns[split:]).float()
        y_val = torch.from_numpy(train_targets[split:]).float()

        settings = self._deep_ts_settings()
        bs = settings['batch_size']
        train_loader = _DL(TensorDataset(X_tr, y_tr), batch_size=bs, shuffle=True)
        val_loader = _DL(TensorDataset(X_val, y_val), batch_size=bs, shuffle=False)

        # start at the mean of the training targets instead of 0 (log RV sits around -2.7)
        with torch.no_grad():
            model.head.bias.fill_(float(y_tr.mean()))

        loss_fn = SingleTaskLoss(float(self.cfg_train.get('huber_delta', 1.0)))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings['learning_rate'],
            weight_decay=settings['weight_decay'],
        )
        model = model.to(device)

        num_epochs = settings['num_epochs']
        clip_norm  = float(self.cfg_train.get('gradient_clip_norm', 1.0))
        patience = settings['patience']
        min_delta = settings['min_delta']

        ckpt_dir = (self.root / 'outputs' / 'checkpoints' / 'baselines'
                    / f'fold_{fold_idx}' / name)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / 'best.pt'
        ckpt_path.unlink(missing_ok=True)     # never reload a checkpoint left by an earlier run

        best_val = float('inf')
        patience_ctr = 0

        for epoch in range(num_epochs):
            model.train()
            for X_b, y_b in train_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                optimizer.zero_grad()
                loss_fn(model(X_b), y_b).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    val_losses.append(loss_fn(model(X_b.to(device)), y_b.to(device)).item())
            val_loss = float(np.mean(val_losses))

            if val_loss < best_val - min_delta:
                best_val = val_loss
                patience_ctr = 0
                save_checkpoint(model, optimizer, epoch, val_loss, ckpt_path)
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    logger.info('Fold %d | %s early stop @ epoch %d (best=%.4f)',
                                fold_idx, name, epoch, best_val)
                    break

        if ckpt_path.exists():
            load_checkpoint(str(ckpt_path), model)

    @torch.no_grad()
    def _predict_deep_ts(
        self,
        model: "torch.nn.Module",
        test_returns: np.ndarray,
        device: "torch.device",
    ) -> np.ndarray:
        """Run a trained deep_ts model on test_returns and return log(RV) predictions."""
        model.eval()
        X = torch.from_numpy(test_returns).float().to(device)
        return model(X).cpu().numpy()

    def _boosting_features(self, build_boosting_features) -> pd.DataFrame:
        """Hand-made features for every sample of the dataset, built once and sliced per fold."""
        if self._boosting_cache is None:
            data = self._collect_baseline_data(self.dataset)
            self._boosting_cache = pd.DataFrame([
                build_boosting_features(data['surfaces'][i], data['returns_tensors'][i],
                                        data['vol_histories'][i], data['market_states'][i])
                for i in range(len(data['forward_rv']))
            ])
        return self._boosting_cache

    def _run_baselines(self, train_ds, test_ds, fold_idx: int) -> None:
        """Fit all enabled baselines on train_ds, predict on test_ds, save parquet."""
        cfg_bl = self.cfg_train.get('baselines', {})
        enabled = [k for k in ('persistence', 'har_rv', 'har_iv', 'garch', 'boosting', 'deep_ts')
                   if cfg_bl.get(k, False)]
        if not enabled:
            return

        device = pick_device()
        set_seed(int(self.cfg.get('seed', 42)) + fold_idx)

        logger.info('Fold %d | fitting baselines: %s', fold_idx, enabled)
        train = self._collect_baseline_data(train_ds)
        test  = self._collect_baseline_data(test_ds)
        n_test = len(test['trailing_log_rv'])

        records: dict = {
            'date':      test['dates'],
            'symbol':    test['symbols'],
            'target_rv': test['forward_rv'].tolist(),
        }

        # Persistence: log(rv_21) carried forward
        if 'persistence' in enabled:
            from ..baselines.persistence import PersistanceBaseline
            bl = PersistanceBaseline()
            records['persistence'] = bl.predict(test['trailing_log_rv']).tolist()
            logger.info('Fold %d | persistence done', fold_idx)

        # HAR on each symbol's own trailing realised vol (5 / 21 / 63 days and |r_t|), and the
        # same with 21-day implied vol added. The *_adj columns add the QLIKE level shift
        # fitted on the training split, so they are judged on QLIKE at their best level
        # (har_iv_adj is the model's own anchor forecast).
        from ..baselines.har_rv import HAR_TIERS, HAR_IV_TIERS, HARRVBaseline, TieredOLS, qlike_level_shift
        for name, tiers in (('har_rv', HAR_TIERS), ('har_iv', HAR_IV_TIERS)):
            if name not in enabled:
                continue
            ols = TieredOLS(tiers).fit(train['anchors'], train['forward_rv'])
            preds = ols.predict(test['anchors'])
            shift = qlike_level_shift(ols.predict(train['anchors']), train['forward_rv'])
            records[name] = preds.astype(np.float32).tolist()
            records[f'{name}_adj'] = (preds + shift).astype(np.float32).tolist()
            logger.info('Fold %d | %s done (QLIKE level shift %.3f)', fold_idx, name, shift)

        # The HAR column of the runs up to V5, kept so old and new tables can be compared. Its
        # 5- and 21-row averages run over the pooled panel (rows of different symbols), so it is
        # not a HAR model of any one stock.
        if 'har_rv' in enabled:
            bl = HARRVBaseline()
            bl.fit(train['trailing_log_rv'], train['forward_rv'])
            X_test = bl._build_features(test['trailing_log_rv'])
            records['har_rv_pooled'] = bl.reg.predict(X_test).astype(np.float32).tolist()

        # GARCH(1,1): fit on training log-return series, predict h-step-ahead vol
        if 'garch' in enabled:
            from ..baselines.garch import GARCHBaseline
            horizon = (self.cfg.get('data', {})
                       .get('targets', {})
                       .get('forward_horizon', 21))
            bl = GARCHBaseline(horizon=horizon)
            try:
                bl.fit(train['log_returns'])
                forecast_rv = bl.predict()                  # raw RV units
                forecast_log_rv = float(np.log(max(forecast_rv, 1e-10)))
                records['garch'] = [forecast_log_rv] * n_test
                logger.info('Fold %d | GARCH done (log_rv=%.4f)', fold_idx, forecast_log_rv)
            except Exception as exc:
                logger.warning('Fold %d | GARCH failed: %s', fold_idx, exc)
                records['garch'] = [float('nan')] * n_test

        # Boosting: LightGBM on hand-engineered features
        if 'boosting' in enabled:
            from ..baselines.boosting import BoostingBaseline, build_boosting_features
            try:
                features = self._boosting_features(build_boosting_features)
                train_feat_df = features.iloc[train_ds.positions].reset_index(drop=True)
                test_feat_df  = features.iloc[test_ds.positions].reset_index(drop=True)
                bl = BoostingBaseline()
                bl.fit(train_feat_df, train['forward_rv'])
                records['boosting'] = bl.predict(test_feat_df).tolist()
                logger.info('Fold %d | boosting done', fold_idx)
            except Exception as exc:
                logger.warning('Fold %d | boosting failed: %s', fold_idx, exc)
                records['boosting'] = [float('nan')] * n_test

        # deep_ts (LSTM, GRU, TCN) — trained per fold with early stopping
        if 'deep_ts' in enabled:
            from ..baselines.deep_ts import LSTMBaseline, GRUBaseline, TCNBaseline
            input_dim = int(train['returns_tensors'].shape[-1])
            _dt_flags = cfg_bl.get('deep_ts_models', {})
            _all_deep = {
                'deep_ts_lstm': LSTMBaseline,
                'deep_ts_gru': GRUBaseline,
                'deep_ts_tcn': TCNBaseline,
            }
            deep_models = {
                name: cls(input_dim=input_dim)
                for name, cls in _all_deep.items()
                if _dt_flags.get(name.replace('deep_ts_', ''), True)
            }
            for col_name, model in deep_models.items():
                try:
                    self._train_deep_ts(
                        model, col_name,
                        train['returns_tensors'], train['forward_rv'],
                        fold_idx, device,
                    )
                    records[col_name] = self._predict_deep_ts(
                        model, test['returns_tensors'], device,
                    ).tolist()
                    logger.info('Fold %d | %s done', fold_idx, col_name)
                except Exception as exc:
                    logger.warning('Fold %d | %s failed: %s', fold_idx, col_name, exc)
                    records[col_name] = [float('nan')] * n_test

        path = self.root / 'outputs' / 'predictions' / f'fold_{fold_idx}_baseline_preds.parquet'
        pd.DataFrame(records).to_parquet(path, index=False)
        logger.info('Fold %d | saved baseline predictions -> %s', fold_idx, path)

    # ── ensemble members ──

    def _seeds(self) -> list[int]:
        """Seeds of the ensemble members: training.ensemble.seeds when enabled, else the project seed."""
        ens = self.cfg_train.get('ensemble', {})
        if ens.get('enabled', False):
            seeds = [int(s) for s in ens.get('seeds', [])][:int(ens.get('num_members', len(ens.get('seeds', []))))]
            if seeds:
                return seeds
        return [int(self.cfg.get('seed', 42))]

    @staticmethod
    def _ckpt_name(member: int, seed: int) -> str:
        """best.pt for the first member (the file the explain scripts load), best_seed<seed>.pt for the rest."""
        return 'best.pt' if member == 0 else f'best_seed{seed}.pt'

    def _previous_weights(self, fold_idx: int, ckpt_name: str) -> dict | None:
        """Weights the given member ended fold_idx with, read from its checkpoint (None if there is none)."""
        path = self.root / 'outputs' / 'checkpoints' / f'fold_{fold_idx}' / ckpt_name
        if fold_idx < 0 or not path.exists():
            return None
        return torch.load(path, map_location='cpu', weights_only=False)['model_state_dict']

    @torch.no_grad()
    def _predict(self, model, batches) -> dict[str, np.ndarray]:
        """Model outputs for every sample of an unshuffled split, as numpy arrays."""
        model.eval()
        keys = ('rv_forecast', 'rv_anchor', 'tail_prob', 'gate_weights', 'expert_preds')
        parts = {key: [] for key in keys}
        for batch in batches:
            outputs = model(batch['surface'], batch['returns'], batch['vol_history'], batch['market_state'],
                            anchors=batch['anchors'], regime=batch['target_regime'])
            for key in keys:
                parts[key].append(outputs[key].float().cpu().numpy())
        return {key: np.concatenate(values) for key, values in parts.items()}

    @staticmethod
    def _assemble_predictions(test_ds, members: list[dict], seeds: list[int], num_regimes: int = 6) -> pd.DataFrame:
        """
        One row per test sample. rv_pred / tail_prob / gate_k / expert_k are the average over
        the ensemble members; rv_pred_seed<seed> keeps each member's own forecast.

        p_regime_k is 1 for the sample's rule-based regime and 0 elsewhere: the regime is known
        on the sample date and is an input of the model, no longer a prediction.
        """
        targets = test_ds.arrays('targets')
        regime = targets[:, 2].astype(int)
        stack = {key: np.stack([m[key] for m in members]) for key in members[0]}
        df = pd.DataFrame({
            'date': test_ds.index['date'].astype(str).to_numpy(),
            'symbol': test_ds.index['symbol'].astype(str).to_numpy(),
            'rv_pred': stack['rv_forecast'].mean(axis=0),
            'rv_pred_std': stack['rv_forecast'].std(axis=0),
            'rv_anchor': stack['rv_anchor'].mean(axis=0),
            'tail_prob': stack['tail_prob'].mean(axis=0),
            'regime_pred': regime,
            'target_rv': targets[:, 0],
            'target_tail': targets[:, 1].astype(int),
            'target_regime': regime,
        })
        for seed, member in zip(seeds, members):
            df[f'rv_pred_seed{seed}'] = member['rv_forecast']
        for k in range(num_regimes):
            df[f'p_regime_{k}'] = (regime == k).astype(np.float32)
        for k in range(stack['gate_weights'].shape[2]):
            df[f'gate_{k}'] = stack['gate_weights'].mean(axis=0)[:, k]
        for k in range(stack['expert_preds'].shape[2]):
            df[f'expert_{k}'] = stack['expert_preds'].mean(axis=0)[:, k]
        return df

    def run(self, start_fold: int = 0, end_fold: int | None = None) -> list[dict]:
        """
        Execute walk-forward folds. Returns list of per-fold result dicts.

        Args:
            start_fold: first fold index to run (inclusive). Use to resume after failure;
                        with warm_start the previous fold's checkpoints are read back.
            end_fold: last fold index to run (exclusive). None means run all remaining folds.

        Each result dict:
            {fold_idx, train_start, test_end, best_val_loss, members,
             n_test_samples, predictions_path}
        """
        fold_specs = self.compute_fold_specs()
        fold_specs = [s for s in fold_specs if s.fold_idx >= start_fold]
        if end_fold is not None:
            fold_specs = [s for s in fold_specs if s.fold_idx < end_fold]
        logger.info("Walk-forward: running folds %d-%s (%d total)",
                    start_fold, end_fold - 1 if end_fold is not None else "end", len(fold_specs))

        wandb.init(
            project=self.cfg.get('wandb', {}).get('project','surfacealpha'),
            config = self.cfg,
            reinit=True
        )

        device = pick_device()
        seeds = self._seeds()
        batch_size = int(self.cfg_train.get('batch_size', 64))
        warm = self.cfg_train.get('warm_start', {})
        warm_enabled = bool(warm.get('enabled', False))
        warm_overrides = {name: warm[name] for name in ('num_epochs', 'patience', 'learning_rate')
                          if warm.get(name) is not None}
        logger.info('Ensemble seeds: %s | warm start: %s', seeds, warm_enabled)

        weights: dict[int, dict] = {}     # seed -> weights the member ended the previous fold with
        all_results = []

        for spec in fold_specs:
            k = spec.fold_idx
            logger.info(
                'Fold %d | train %s -> %s | val %s -> %s | test %s -> %s',
                k, spec.train_start, spec.train_end,
                spec.val_start, spec.val_end,
                spec.test_start, spec.test_end
            )

            # slice dataset
            train_ds = self.dataset.get_subset(spec.train_start, spec.train_end)
            val_ds = self.dataset.get_subset(spec.val_start, spec.val_end)
            test_ds = self.dataset.get_subset(spec.test_start, spec.test_end)
            logger.info(
                "Fold %d | sizes - train=%d val=%d test=%d",
                k, len(train_ds), len(val_ds), len(test_ds),
            )

            train_batches = TensorBatches(train_ds, batch_size, device, shuffle=True)
            val_batches = TensorBatches(val_ds, batch_size, device)
            test_batches = TensorBatches(test_ds, batch_size, device)
            scaler_inputs = [train_ds.arrays(name) for name in SCALED_INPUTS]
            train_anchors, train_target = train_ds.arrays('anchors'), train_ds.arrays('targets')[:, 0]

            members, member_info = [], []
            for i, seed in enumerate(seeds):
                set_seed(seed * 1000 + k)
                train_batches.reseed(seed * 1000 + k)
                ckpt_name = self._ckpt_name(i, seed)

                model = SurfaceAlphaModel(self.cfg)
                previous = None
                if warm_enabled:
                    previous = weights.get(seed) or self._previous_weights(k - 1, ckpt_name)
                if previous is not None:
                    model.load_state_dict(previous)
                if i == 0:
                    logger.info('Fold %d | params: %s', k, model.count_parameters())

                # input standardisation and anchor forecast from the training split only
                # (both are saved inside the checkpoint)
                model.input_scaler.fit(*scaler_inputs)
                model.anchor.fit(train_anchors, train_target)

                trainer = Trainer(
                    cfg=self.cfg, model=model,
                    train_loader=train_batches, val_loader=val_batches,
                    fold_idx=k, output_dir=str(self.root), model_type='full', ckpt_name=ckpt_name,
                    **(warm_overrides if previous is not None else {}),
                )
                best_val = trainer.fit(keep_initial=previous is not None)
                weights[seed] = {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}

                members.append(self._predict(model, test_batches))
                member_info.append({
                    'seed': seed, 'warm_started': previous is not None, 'best_val_vol_loss': best_val,
                    'best_epoch': trainer.best_epoch, 'epochs_run': trainer.epochs_run,
                    'anchor_level_shift': float(model.anchor.level_shift),
                })
                logger.info('Fold %d | seed %d | best val vol loss %.4f at epoch %d (%d run)',
                            k, seed, best_val, trainer.best_epoch, trainer.epochs_run)

            # ensemble test-set predictions
            preds_df = self._assemble_predictions(test_ds, members, seeds)
            preds_path = (
                self.root / 'outputs' / 'predictions' / f'fold_{k}_test_preds.parquet'
            )
            preds_df.to_parquet(preds_path, index=False)
            logger.info("Fold %d | saved %d predictions -> %s", k, len(preds_df), preds_path)

            # baselines
            self._run_baselines(train_ds, test_ds, k)

            result ={
                'fold_idx': k,
                'train_start': spec.train_start,
                'train_end': spec.train_end,
                'val_start': spec.val_start,
                'val_end': spec.val_end,
                'test_start': spec.test_start,
                'test_end': spec.test_end,
                'n_train_samples': len(train_ds),
                'best_val_loss': float(np.mean([m['best_val_vol_loss'] for m in member_info])),
                'members': member_info,
                'regime_is_input': True,
                'n_test_samples': len(preds_df),
                'predictions_path': str(preds_path)
            }
            all_results.append(result)

            # save fold summary json
            summary_path = self.root / 'outputs' / f'fold_{k}_summary.json'
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, 'w') as f:
                json.dump(result, f, indent=2, default=str)

        if wandb.run is not None:
            wandb.finish()

        logger.info('Walk forward complete. %d folds run.', len(all_results))
        return all_results
