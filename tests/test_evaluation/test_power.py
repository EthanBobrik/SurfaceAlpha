"""Tests for evaluation/power.py — what the folds can detect, and how often a three-fold rule passes."""

import numpy as np
import pandas as pd
import pytest

from volregime.evaluation import power, verdict as v


class TestMinimumDetectableGain:
    def test_textbook_value(self):
        """Two-sided 5% and 80% power: 1.96 + 0.84 standard errors."""
        assert power.minimum_detectable_gain(0.01) == pytest.approx(0.01 * (1.959964 + 0.841621), rel=1e-5)

    def test_a_stricter_test_needs_a_larger_gain(self):
        assert power.minimum_detectable_gain(0.01, alpha=0.05 / 6) > power.minimum_detectable_gain(0.01, alpha=0.05)

    def test_scales_with_the_standard_error(self):
        assert power.minimum_detectable_gain(0.02) == pytest.approx(2 * power.minimum_detectable_gain(0.01))


def _panel(effect, n_folds=8, days_per_fold=63, n_names=4, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_folds * days_per_fold)
    dates = np.repeat(days, n_names)
    folds = np.repeat(np.arange(n_folds), days_per_fold * n_names)
    reference = rng.normal(0.0, 1.0, len(dates))
    candidate = reference - effect + rng.normal(0.0, 0.3, len(dates))
    return candidate, reference, dates, folds


class TestTripleOutcomes:
    def test_one_row_per_run_of_three_consecutive_folds(self):
        out = power.triple_outcomes(*_panel(0.1))
        assert len(out) == 6                                         # folds 0-2, 1-3, ..., 5-7
        assert list(out["first_fold"]) == [0, 1, 2, 3, 4, 5]
        assert set(out.columns) >= {"gain", "dm_stat", "folds_better", "outcome"}

    def test_a_large_real_effect_is_confirmed_every_time(self):
        out = power.triple_outcomes(*_panel(0.5))
        assert (out["outcome"] == v.CONFIRMED).all() and (out["folds_better"] == 3).all()

    def test_each_row_is_the_holdout_rule_applied_to_its_three_folds(self):
        candidate, reference, dates, folds = _panel(0.05, seed=2)
        row = power.triple_outcomes(candidate, reference, dates, folds).iloc[1]
        keep = np.isin(folds, [1, 2, 3])
        gain, se, _ = v.gain_and_error(candidate[keep], reference[keep], dates[keep])
        assert row["gain"] == pytest.approx(gain)
        assert abs(row["dm_stat"]) == pytest.approx(gain / se)
        n_days = len(np.unique(dates[keep]))
        assert row["critical_value"] == pytest.approx(v.fixed_b_critical_value(20, n_days))
        assert row["critical_value"] > 2.2                          # 20 lags on 189 days: not the usual 1.96
        expected = v.holdout_outcome(gain, row["dm_stat"], int(row["folds_better"]), 3, row["critical_value"])
        assert row["outcome"] == expected

    def test_centred_removes_the_average_effect(self):
        """What the rule does when nothing is there: the same noise with the mean difference taken out."""
        out = power.triple_outcomes(*_panel(0.5), centred=True)
        assert abs(out["gain"].mean()) < 0.02
        assert (out["outcome"] == v.CONFIRMED).mean() < 0.5

    def test_pass_rates_add_up_to_one(self):
        rates = power.outcome_rates(power.triple_outcomes(*_panel(0.05, seed=3)))
        assert set(rates) == {v.CONFIRMED, v.CONSISTENT, v.NOT_CONFIRMED}
        assert sum(rates.values()) == pytest.approx(1.0)
