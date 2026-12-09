"""
Mini-batches of one dataset split, held as tensors on the training device.

A DataLoader over SurfaceAlphaDataset builds every sample as a dict of small tensors
and collates them, which cost more than the model's forward and backward pass. The
whole split fits in memory many times over, so it is moved to the device once and a
batch is a single index into it.
"""

import torch

INPUT_ARRAYS = ("surface", "returns", "vol_history", "market_state", "anchors")


class TensorBatches:
    def __init__(self, dataset, batch_size: int, device: torch.device | str = "cpu",
                 shuffle: bool = False, seed: int = 0):
        """
        Args:
            dataset:    SurfaceAlphaDataset (or a subset of one)
            batch_size: rows per batch; the last batch may be smaller
            shuffle:    new random order on every pass (training); False keeps index order
            seed:       seed of the shuffling order
        """
        targets = dataset.arrays("targets")
        self.tensors = {name: torch.from_numpy(dataset.arrays(name)).to(device) for name in INPUT_ARRAYS}
        self.tensors["target_rv"] = torch.from_numpy(targets[:, 0].copy()).to(device)
        self.tensors["target_tail"] = torch.from_numpy(targets[:, 1].copy()).to(device)
        self.tensors["target_regime"] = torch.from_numpy(targets[:, 2].astype("int64")).to(device)
        self.n = len(targets)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.device = device
        self.generator = torch.Generator().manual_seed(int(seed))

    def reseed(self, seed: int) -> None:
        """Restart the shuffling order (one stream per ensemble member)."""
        self.generator.manual_seed(int(seed))

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = torch.randperm(self.n, generator=self.generator).to(self.device) if self.shuffle else None
        for start in range(0, self.n, self.batch_size):
            rows = order[start:start + self.batch_size] if self.shuffle else slice(start, start + self.batch_size)
            yield {name: values[rows] for name, values in self.tensors.items()}
