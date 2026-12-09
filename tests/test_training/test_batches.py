"""Tests for training/batches.py — whole-split tensors on the device."""

import numpy as np
import pytest
import torch

from volregime.training.batches import INPUT_ARRAYS, TensorBatches


class FakeSplit:
    """Stands in for a SurfaceAlphaDataset subset: arrays(name) only."""

    def __init__(self, n=50):
        rng = np.random.default_rng(0)
        self.data = {
            "surface": rng.normal(size=(n, 6, 12, 20)).astype(np.float32),
            "returns": rng.normal(size=(n, 60, 6)).astype(np.float32),
            "vol_history": rng.normal(size=(n, 11)).astype(np.float32),
            "market_state": rng.normal(size=(n, 5)).astype(np.float32),
            "anchors": rng.normal(size=(n, 8)).astype(np.float32),
            "targets": np.stack([np.arange(n), np.arange(n) % 2, np.arange(n) % 6], axis=1).astype(np.float32),
        }

    def arrays(self, name):
        return self.data[name]


@pytest.fixture()
def split():
    return FakeSplit(50)


class TestTensorBatches:
    def test_batch_keys_and_shapes(self, split):
        batch = next(iter(TensorBatches(split, batch_size=16)))
        assert set(batch) == set(INPUT_ARRAYS) | {"target_rv", "target_tail", "target_regime"}
        assert batch["surface"].shape == (16, 6, 12, 20) and batch["anchors"].shape == (16, 8)
        assert batch["target_regime"].dtype == torch.int64

    def test_number_of_batches_and_last_partial_batch(self, split):
        batches = list(TensorBatches(split, batch_size=16))
        assert len(batches) == len(TensorBatches(split, batch_size=16)) == 4
        assert [len(b["target_rv"]) for b in batches] == [16, 16, 16, 2]

    def test_unshuffled_order_is_the_dataset_order(self, split):
        rows = torch.cat([b["target_rv"] for b in TensorBatches(split, batch_size=16)])
        assert torch.equal(rows, torch.arange(50, dtype=torch.float32))
        first = next(iter(TensorBatches(split, batch_size=16)))
        np.testing.assert_array_equal(first["surface"].numpy(), split.data["surface"][:16])

    def test_shuffled_pass_visits_every_row_once(self, split):
        rows = torch.cat([b["target_rv"] for b in TensorBatches(split, batch_size=16, shuffle=True, seed=3)])
        assert sorted(rows.tolist()) == list(range(50))
        assert rows.tolist() != list(range(50))

    def test_rows_of_a_shuffled_batch_stay_aligned(self, split):
        batch = next(iter(TensorBatches(split, batch_size=16, shuffle=True, seed=3)))
        rows = batch["target_rv"].long().numpy()
        np.testing.assert_array_equal(batch["anchors"].numpy(), split.data["anchors"][rows])
        np.testing.assert_array_equal(batch["target_regime"].numpy(), rows % 6)

    def test_each_pass_is_a_new_order_and_reseeding_repeats_it(self, split):
        batches = TensorBatches(split, batch_size=50, shuffle=True, seed=7)
        first = next(iter(batches))["target_rv"].tolist()
        second = next(iter(batches))["target_rv"].tolist()
        batches.reseed(7)
        assert first != second
        assert next(iter(batches))["target_rv"].tolist() == first
