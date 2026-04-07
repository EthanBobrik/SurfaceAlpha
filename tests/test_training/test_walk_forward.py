"""Tests for training/walk_forward.py — FoldSpec and WalkForwardOrchestrator."""

import pytest
from dataclasses import fields
from unittest.mock import MagicMock

from volregime.training.walk_forward import FoldSpec, WalkForwardOrchestrator


class TestFoldSpec:
    def test_construction(self):
        spec = FoldSpec(
            fold_idx=0,
            train_start="2020-01-01", train_end="2021-12-31",
            embargo_start="2022-01-01", embargo_end="2022-01-07",
            val_start="2022-01-10", val_end="2022-03-31",
            test_start="2022-04-01", test_end="2022-06-30",
        )
        assert spec.fold_idx == 0
        assert spec.train_end < spec.embargo_start
        assert spec.embargo_end < spec.val_start
        assert spec.val_end < spec.test_start

    def test_all_fields_present(self):
        expected = {"fold_idx", "train_start", "train_end", "embargo_start",
                    "embargo_end", "val_start", "val_end", "test_start", "test_end"}
        assert {f.name for f in fields(FoldSpec)} == expected


WF_CFG = {
    "training": {
        "walk_forward": {
            "train_window_days": 100,
            "val_window_days":    20,
            "test_window_days":   20,
            "embargo_days":        5,
            "step_days":          20,
            "num_folds":           4,
            "mode":           "expanding",
        }
    }
}


def _mock_dataset(n_dates=300):
    from datetime import date, timedelta
    start = date(2020, 1, 2)
    dates = [str(start + timedelta(days=i)) for i in range(n_dates)]
    ds = MagicMock()
    ds.get_dates.return_value = dates
    return ds, dates


class TestComputeFoldSpecs:
    def test_returns_list_of_fold_specs(self):
        ds, _ = _mock_dataset()
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert all(isinstance(s, FoldSpec) for s in specs)

    def test_correct_number_of_folds(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert len(specs) == 4

    def test_fewer_folds_when_dataset_short(self):
        ds, _ = _mock_dataset(160)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert len(specs) < 4

    def test_fold_indices_sequential(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        assert [s.fold_idx for s in specs] == list(range(len(specs)))

    def test_date_ordering_within_fold(self):
        ds, _ = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            assert spec.train_start <= spec.train_end
            assert spec.train_end   <  spec.embargo_start
            assert spec.embargo_end <  spec.val_start
            assert spec.val_end     <  spec.test_start
            assert spec.test_start  <= spec.test_end

    def test_embargo_width(self):
        ds, dates = _mock_dataset(400)
        embargo_days = WF_CFG["training"]["walk_forward"]["embargo_days"]
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            start_idx = dates.index(spec.embargo_start)
            end_idx   = dates.index(spec.embargo_end)
            assert (end_idx - start_idx + 1) == embargo_days

    def test_test_windows_non_overlapping(self):
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs()
        for i in range(1, len(specs)):
            assert specs[i].test_start > specs[i - 1].test_end

    def test_expanding_mode_train_start_is_first_date(self):
        ds, dates = _mock_dataset(400)
        for spec in WalkForwardOrchestrator(WF_CFG, ds, output_dir="/tmp").compute_fold_specs():
            assert spec.train_start == dates[0]

    def test_rolling_mode_train_start_advances(self):
        import copy
        cfg = copy.deepcopy(WF_CFG)
        cfg["training"]["walk_forward"]["mode"] = "rolling"
        ds, _ = _mock_dataset(400)
        specs = WalkForwardOrchestrator(cfg, ds, output_dir="/tmp").compute_fold_specs()
        if len(specs) >= 2:
            assert specs[1].train_start > specs[0].train_start
