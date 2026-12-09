"""Tests for scripts/tail_head_check.py — does the tail head rank tail events better than the vol forecast does?"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "tail_head_check.py"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("tail_head_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _preds():
    rng = np.random.default_rng(0)
    n = 900
    signal = rng.normal(size=n)
    frame = pd.DataFrame({"fold": np.repeat([0, 1, 2], n // 3), "target_tail": (signal + rng.normal(0, 0.5, n) > 1.0).astype(int),
                          "sharp": signal, "noisy": signal + rng.normal(0, 3.0, n)})
    frame.loc[frame["fold"] == 2, "target_tail"] = 0                    # a fold with no tail event
    return frame


class TestRankingAuc:
    def test_per_fold_mean_and_pooled_auc_for_each_column(self, check):
        preds = _preds()
        out = check.ranking_auc(preds, ["sharp", "noisy"])
        with_events = preds[preds["fold"] < 2]
        per_fold = np.mean([roc_auc_score(g["target_tail"], g["sharp"]) for _, g in with_events.groupby("fold")])
        assert out["sharp"]["mean_per_fold"] == pytest.approx(per_fold)
        assert out["sharp"]["pooled"] == pytest.approx(roc_auc_score(preds["target_tail"], preds["sharp"]))
        assert out["sharp"]["mean_per_fold"] > out["noisy"]["mean_per_fold"]

    def test_folds_without_both_outcomes_are_left_out_and_counted(self, check):
        out = check.ranking_auc(_preds(), ["sharp"])
        assert out["folds_scored"] == 2 and out["folds"] == 3

    def test_folds_won_against_the_first_column(self, check):
        out = check.ranking_auc(_preds(), ["noisy", "sharp"])
        assert out["sharp"]["folds_above_first"] == 2 and "folds_above_first" not in out["noisy"]
