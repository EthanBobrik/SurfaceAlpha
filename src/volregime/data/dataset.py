import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class SurfaceAlphaDataset(Dataset):
    """
    PyTorch Dataset over the samples built by scripts/build_surface.py.

    processed_dir holds one stacked file per symbol (arrays/<SYMBOL>.npz) and
    sample_index.parquet, which gives every sample's date, symbol and row inside
    its symbol's arrays. Everything is loaded into memory once, on first use, and
    shared by every subset, so there is no file I/O in the training loop.

    Values are returned raw (no normalisation); the model standardises its own inputs.
    """

    def __init__(self, sample_index_path, processed_dir):
        """
        Args:
            sample_index_path: path to sample_index.parquet
            processed_dir: root of data/processed/
        """
        self.processed_dir = Path(processed_dir)
        self.index = pd.read_parquet(sample_index_path).reset_index(drop=True)
        if "row" not in self.index.columns:
            raise ValueError(
                f"{sample_index_path} is in the per-sample .pt layout used up to V5. "
                "Rebuild it with scripts/build_surface.py."
            )
        self._store = {}                              # name -> array aligned with the full index; shared by subsets
        self._positions = np.arange(len(self.index))  # rows of the store this (sub)set covers
        self._set_meta()
        logger.info("Dataset loaded: %d samples", len(self.index))

    def _set_meta(self):
        self._dates = self.index["date"].astype(str).tolist()
        self._symbols = self.index["symbol"].astype(str).tolist()
        n = len(self.index)
        self._obs_frequency = (self.index["obs_frequency"].astype(str).tolist()
                               if "obs_frequency" in self.index.columns else ["daily"] * n)
        self._is_gap_filled = (self.index["is_gap_filled"].astype(bool).tolist()
                               if "is_gap_filled" in self.index.columns else [False] * n)

    def _load_store(self):
        """Read every symbol's arrays once and line them up with the index."""
        if self._store:
            return
        logger.info("Loading %d samples into memory...", len(self.index))
        rows = self.index["row"].to_numpy()
        for symbol, positions in self.index.groupby("symbol", sort=False).indices.items():
            with np.load(self.processed_dir / "arrays" / f"{symbol}.npz") as arrays:
                for name in arrays.files:
                    values = arrays[name][rows[positions]]
                    if name not in self._store:
                        self._store[name] = np.empty((len(self.index),) + values.shape[1:], dtype=values.dtype)
                    self._store[name][positions] = values
        logger.info("Data ready.")

    def arrays(self, name: str) -> np.ndarray:
        """Stacked array of one input for this (sub)set, in index order.

        Names: surface, returns, vol_history, market_state, anchors, targets.
        """
        self._load_store()
        return self._store[name][self._positions]

    @property
    def positions(self) -> np.ndarray:
        """Rows of the full dataset that this (sub)set covers, in index order."""
        return self._positions

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        self._load_store()
        p = self._positions[idx]
        targets = self._store["targets"][p]
        return {
            "surface": torch.from_numpy(self._store["surface"][p]),
            "returns": torch.from_numpy(self._store["returns"][p]),
            "vol_history": torch.from_numpy(self._store["vol_history"][p]),
            "market_state": torch.from_numpy(self._store["market_state"][p]),
            "anchors": torch.from_numpy(self._store["anchors"][p]),
            "target_rv": torch.tensor(targets[0]),
            "target_tail": torch.tensor(targets[1]),
            "target_regime": torch.tensor(targets[2]),   # rule-based regime ON the sample date (known, an input)
            "meta": {
                "date": self._dates[idx],
                "symbol": self._symbols[idx],
                "obs_frequency": self._obs_frequency[idx],
                "is_gap_filled": self._is_gap_filled[idx],
            }
        }

    def get_subset(self, start_date, end_date):
        """Return a new dataset filtered to a date range (for walk-forward splits)."""
        self._load_store()
        mask = ((self.index['date'] >= str(start_date)) & (self.index['date'] <= str(end_date))).to_numpy()
        subset = SurfaceAlphaDataset.__new__(SurfaceAlphaDataset)
        subset.processed_dir = self.processed_dir
        subset.index = self.index[mask].reset_index(drop=True)
        subset._store = self._store                  # shared, not copied
        subset._positions = self._positions[mask]
        subset._set_meta()
        return subset

    def get_dates(self):
        """Return sorted unique dates."""
        return sorted(self.index['date'].unique())

    def get_symbols(self):
        """Return unique symbols."""
        return list(self.index['symbol'].unique())

    def get_regime_weights(self, n_classes: int = 6) -> "torch.Tensor":
        """Compute inverse-frequency class weights for CrossEntropyLoss.

        Returns a float32 tensor of shape (n_classes,) where weight[c] = N / (n_classes * count[c]).
        Classes absent from this split get weight 0.0.
        """
        labels = self.arrays("targets")[:, 2].astype(int)
        labels = labels[(labels >= 0) & (labels < n_classes)]
        counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
        weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1.0)), 0.0)
        return torch.tensor(weights, dtype=torch.float32)
