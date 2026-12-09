"""
Tests for the panel Diebold-Mariano test and the paired block bootstrap.
"""

import numpy as np
import pandas as pd
import pytest

from volregime.evaluation.forecast_metrics import qlike
from volregime.evaluation.stat_tests import (
    block_bootstrap_sharpe_diff,
    diebold_mariano_panel,
    per_sample_log_mse,
    per_sample_qlike,
)


def _panel(n_dates=300, n_syms=5, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=n_dates).values, n_syms)
    return rng, dates


class TestPerSampleLosses:
    def test_qlike_mean_matches_aggregate(self):
        rng = np.random.default_rng(1)
        p, t = rng.normal(-3, 0.3, 200), rng.normal(-3, 0.3, 200)
        assert np.isclose(per_sample_qlike(p, t).mean(), qlike(p, t))

    def test_log_mse_zero_for_perfect(self):
        t = np.linspace(-4, -2, 50)
        assert np.allclose(per_sample_log_mse(t, t), 0.0)


class TestDieboldMarianoPanel:
    def test_detects_better_forecast(self):
        rng, dates = _panel()
        base = rng.normal(1.0, 0.2, len(dates))
        stat, p = diebold_mariano_panel(base, base + 0.3 + rng.normal(0, 0.05, len(dates)), dates)
        assert stat < 0 and p < 0.05

    def test_identical_losses(self):
        rng, dates = _panel()
        base = rng.normal(1.0, 0.2, len(dates))
        assert diebold_mariano_panel(base, base, dates) == (0.0, 1.0)

    def test_common_shock_is_not_overcounted(self):
        # the differential is one shared draw per date: more symbols must not add significance
        rng = np.random.default_rng(3)
        n_dates = 300
        shock = rng.normal(0.0, 1.0, n_dates)
        few = diebold_mariano_panel(np.repeat(shock, 2), np.zeros(2 * n_dates),
                                    np.repeat(pd.bdate_range("2020-01-01", periods=n_dates).values, 2))
        many = diebold_mariano_panel(np.repeat(shock, 50), np.zeros(50 * n_dates),
                                     np.repeat(pd.bdate_range("2020-01-01", periods=n_dates).values, 50))
        assert np.isclose(few[0], many[0]) and np.isclose(few[1], many[1])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            diebold_mariano_panel(np.ones(10), np.ones(10), np.arange(9))


class TestBlockBootstrapSharpeDiff:
    def test_identical_series(self):
        r = np.random.default_rng(0).normal(0.0005, 0.01, 1000)
        out = block_bootstrap_sharpe_diff(r, r, n_boot=500)
        assert out["diff"] == 0.0 and out["ci_low"] <= 0.0 <= out["ci_high"]

    def test_clear_improvement_excludes_zero(self):
        r = np.random.default_rng(0).normal(0.0, 0.01, 2000)
        out = block_bootstrap_sharpe_diff(r + 0.002, r, n_boot=1000)
        assert out["diff"] > 0 and out["ci_low"] > 0 and out["p_value"] < 0.05

    def test_seed_is_reproducible(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(0.0004, 0.01, 800), rng.normal(0.0002, 0.01, 800)
        assert block_bootstrap_sharpe_diff(a, b, n_boot=300, seed=7) == \
               block_bootstrap_sharpe_diff(a, b, n_boot=300, seed=7)

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            block_bootstrap_sharpe_diff(np.ones(10), np.ones(10))
