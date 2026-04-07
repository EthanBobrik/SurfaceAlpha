"""
Tests for evaluation/:
    forecast_metrics.py — vol accuracy, classification, per-regime breakdown
    economic_metrics.py — Sharpe, Sortino, MDD, Calmar, turnover, benchmarks
    stat_tests.py — Diebold-Mariano, Mincer-Zarnowitz, compare_all_models
"""

import numpy as np
import pytest

from volregime.evaluation.forecast_metrics import (
    bias, brier_score, compute_classification_metrics,
    compute_per_regime_vol_metrics, compute_vol_metrics,
    hit_rate, mape, ql_loss, qlike, r2_score,
    regime_accuracy, regime_calibration, rmse,
)
from volregime.evaluation.economic_metrics import (
    calmar_ratio, compute_benchmark_metrics, compute_economic_metrics,
    max_drawdown, sharpe_ratio, sortino_ratio, turnover,
)
from volregime.evaluation.stat_tests import (
    compare_all_models, diebold_mariano, mincer_zarnowitz,
)


# Deterministic unit tests

class TestQLIKEUnit:
    def test_perfect_forecast(self):
        t = np.array([-1.9, -2.0, -1.5])
        expected = (2.0 * t + 1.0).mean()
        assert np.allclose(qlike(t, t), expected, rtol=1e-6)

    def test_lower_better(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        assert qlike(log_rv_pred_good, log_rv_true) < qlike(log_rv_pred_bad, log_rv_true)


class TestQLLossUnit:
    def test_perfect_is_zero(self):
        t = np.array([-1.0, -2.0])
        assert np.isclose(ql_loss(t, t), 0.0)

    def test_value(self):
        # (1-2)^2 + (2-3)^2 / 2 = 1.0
        assert np.isclose(ql_loss(np.array([1.0, 2.0]), np.array([2.0, 3.0])), 1.0)

    def test_symmetric(self):
        p, t = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        assert np.isclose(ql_loss(p, t), ql_loss(t, p))


class TestSharpeUnit:
    def test_zero_variance_returns_zero(self):
        assert sharpe_ratio(np.zeros(252)) == 0.0

    def test_sign(self):
        assert sharpe_ratio(np.full(252,  0.001)) > 0
        assert sharpe_ratio(np.full(252, -0.001)) < 0

    def test_known_value(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.001, 0.01, 252)
        assert np.isclose(sharpe_ratio(r), r.mean() / r.std() * np.sqrt(252), rtol=1e-5)


class TestMaxDrawdownUnit:
    def test_monotone_zero_dd(self):
        assert np.isclose(max_drawdown(np.linspace(1.0, 2.0, 100)), 0.0)

    def test_known_drawdown(self):
        # peak=2, trough=1 -> dd = -0.5
        assert np.isclose(max_drawdown(np.array([1.0, 2.0, 1.0, 1.5])), -0.5)

    def test_always_non_positive(self, equity_curve):
        assert max_drawdown(equity_curve) <= 0


# Vol metrics ordering

class TestVolMetricsOrdering:
    def test_mape(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        rv = np.exp(log_rv_true)
        assert mape(np.exp(log_rv_pred_good), rv) < mape(np.exp(log_rv_pred_bad), rv)

    def test_r2(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        rv = np.exp(log_rv_true)
        assert r2_score(np.exp(log_rv_pred_good), rv) > r2_score(np.exp(log_rv_pred_bad), rv)

    def test_rmse(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        rv = np.exp(log_rv_true)
        assert rmse(np.exp(log_rv_pred_good), rv) < rmse(np.exp(log_rv_pred_bad), rv)

    def test_perfect_values(self, log_rv_true):
        rv = np.exp(log_rv_true)
        assert np.isclose(r2_score(rv, rv), 1.0)
        assert np.isclose(rmse(rv, rv), 0.0)
        assert np.isclose(mape(rv, rv), 0.0, atol=1e-6)

    def test_bias_sign(self):
        rv = np.ones(50)
        assert bias(np.full(50, 1.5), rv) > 0 # over-predict
        assert bias(np.full(50, 0.5), rv) < 0 # under-predict


class TestHitRate:
    def test_perfect_direction(self):
        rv_prev = np.ones(10)
        rv_true = np.array([1,2,0.5,1.5,0.8,1.2,0.9,1.1,0.7,1.3], dtype=float)
        assert np.isclose(hit_rate(rv_true.copy(), rv_true, rv_prev), 1.0)

    def test_range(self, log_rv_true, rng):
        rv = np.exp(log_rv_true)
        rv_prev = np.roll(rv, 1); rv_prev[0] = rv[0]
        rv_p = rv + rng.normal(0, 0.01, len(rv))
        assert 0.0 <= hit_rate(rv_p, rv, rv_prev) <= 1.0


class TestComputeVolMetrics:
    def test_keys_no_rv_prev(self, log_rv_true, log_rv_pred_good):
        m = compute_vol_metrics(log_rv_pred_good, log_rv_true)
        assert set(m) >= {"qlike", "ql", "mape", "r2", "bias", "rmse", "n"}
        assert "hit_rate" not in m

    def test_hit_rate_with_rv_prev(self, log_rv_true, log_rv_pred_good):
        rv_prev = np.roll(np.exp(log_rv_true), 1)
        m = compute_vol_metrics(log_rv_pred_good, log_rv_true, rv_prev=rv_prev)
        assert "hit_rate" in m

    def test_good_beats_bad(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        good = compute_vol_metrics(log_rv_pred_good, log_rv_true)
        bad  = compute_vol_metrics(log_rv_pred_bad,  log_rv_true)
        for k in ["qlike", "ql", "mape", "rmse"]:
            assert good[k] < bad[k]
        assert good["r2"] > bad["r2"]


# Classification metrics

class TestBrierScore:
    def test_perfect_zero(self):
        t = np.array([0.0, 1.0, 0.0, 1.0])
        assert np.isclose(brier_score(t, t), 0.0)

    def test_worst_is_one(self):
        t = np.array([0.0, 1.0, 0.0, 1.0])
        assert np.isclose(brier_score(1.0 - t, t), 1.0)

    def test_range(self, tail_prob_good, tail_true):
        assert 0.0 <= brier_score(tail_prob_good, tail_true) <= 1.0


class TestRegimeAccuracy:
    def test_perfect(self):
        t = np.array([0, 1, 2, 3])
        assert np.isclose(regime_accuracy(t, t), 1.0)

    def test_none_correct(self):
        assert np.isclose(regime_accuracy(np.ones(4, int), np.zeros(4, int)), 0.0)

    def test_better_than_random(self, regime_probs, regime_true, rng):
        model  = regime_probs.argmax(axis=1)
        random = rng.integers(0, 6, size=len(regime_true))
        assert regime_accuracy(model, regime_true) > regime_accuracy(random, regime_true)


class TestComputeClassificationMetrics:
    def test_required_keys(self, tail_prob_good, tail_true, regime_probs, regime_true):
        m = compute_classification_metrics(tail_prob_good, tail_true, regime_probs, regime_true)
        assert {"brier_score", "regime_accuracy", "regime_calibration", "tail_auc"} <= set(m)

    def test_all_values_in_range(self, tail_prob_good, tail_true, regime_probs, regime_true):
        m = compute_classification_metrics(tail_prob_good, tail_true, regime_probs, regime_true)
        for k in ["brier_score", "regime_accuracy", "regime_calibration", "tail_auc"]:
            assert 0.0 <= m[k] <= 1.0, f"{k} out of range: {m[k]}"

    def test_per_regime_keys_exist(self, tail_prob_good, tail_true, regime_probs, regime_true):
        m = compute_classification_metrics(tail_prob_good, tail_true, regime_probs, regime_true)
        assert any(k.startswith("regime_acc_") for k in m)


class TestComputePerRegimeVolMetrics:
    def test_all_regime_names_present(self, log_rv_true, log_rv_pred_good, regime_true):
        results = compute_per_regime_vol_metrics(log_rv_pred_good, log_rv_true, regime_true)
        for name in ["bull_quiet","bull_volatile","bear_quiet",
                     "bear_volatile","sideways_quiet","sideways_volatile"]:
            assert name in results

    def test_sparse_returns_nan(self, log_rv_true, log_rv_pred_good):
        labels = np.ones(len(log_rv_true), int)  # regime 0 has 0 samples
        results = compute_per_regime_vol_metrics(log_rv_pred_good, log_rv_true, labels)
        assert np.isnan(results["bull_quiet"]["qlike"])

    def test_populated_regime_has_metrics(self, log_rv_true, log_rv_pred_good, regime_true):
        results = compute_per_regime_vol_metrics(log_rv_pred_good, log_rv_true, regime_true)
        assert not np.isnan(results["bull_quiet"]["qlike"])  # ~30% of 252 obs


# Economic metrics

class TestComputeEconomicMetrics:
    def test_positive_drift(self):
        r = np.full(252, 0.001); eq = np.cumprod(1 + r)
        m = compute_economic_metrics(r, eq)
        assert m["sharpe"] > 0 and m["ann_return_pct"] > 0

    def test_drawdown_non_positive(self, daily_returns, equity_curve):
        m = compute_economic_metrics(daily_returns, equity_curve)
        assert m["max_drawdown_pct"] <= 0

    def test_total_return_matches_equity(self, daily_returns, equity_curve):
        m = compute_economic_metrics(daily_returns, equity_curve)
        assert np.isclose(m["total_return_pct"], round((equity_curve[-1]-1)*100, 3), rtol=1e-4)

    def test_optional_weight_keys(self, daily_returns, equity_curve, weights):
        m = compute_economic_metrics(daily_returns, equity_curve, weights=weights)
        assert {"turnover_ann", "avg_weight", "weight_std"} <= set(m)

    def test_optional_sigma_key(self, daily_returns, equity_curve):
        m = compute_economic_metrics(daily_returns, equity_curve, sigma_hat=np.full(len(daily_returns), 0.10))
        assert "vol_target_tracking" in m


class TestCalmarRatio:
    def test_zero_drawdown_high_value(self):
        r = np.full(100, 0.001); eq = np.linspace(1.0, 1.1, 100)
        assert calmar_ratio(r, eq) > 1000

    def test_positive_for_positive_strategy(self):
        r = np.full(252, 0.001); eq = np.cumprod(1 + r)
        # add a small dip to ensure MDD > 0
        eq[120] = eq[119] * 0.99
        assert calmar_ratio(r, eq) > 0


class TestTurnover:
    def test_constant_zero(self):
        assert np.isclose(turnover(np.ones(252)), 0.0)

    def test_alternating_high(self):
        assert turnover(np.tile([0.0, 1.5], 126)) > 100


class TestSortino:
    def test_negative_returns(self):
        assert sortino_ratio(np.full(100, -0.002)) < 0

    def test_pure_upside_sortino_gte_sharpe(self):
        rng = np.random.default_rng(1)
        r = np.abs(rng.normal(0.002, 0.01, 252))
        assert sortino_ratio(r) >= sharpe_ratio(r)


class TestComputeBenchmarkMetrics:
    def test_keys(self, daily_returns):
        res = compute_benchmark_metrics(daily_returns)
        assert {"buy_and_hold", "inverse_vol"} <= set(res)

    def test_bah_metrics(self, daily_returns):
        bah = compute_benchmark_metrics(daily_returns)["buy_and_hold"]
        assert {"sharpe", "ann_return_pct", "max_drawdown_pct"} <= set(bah)

    def test_inverse_vol_has_weights(self, daily_returns):
        iv = compute_benchmark_metrics(daily_returns)["inverse_vol"]
        assert "turnover_ann" in iv and "avg_weight" in iv


# Statistical tests

class TestDieboldMariano:
    def test_returns_floats(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        a = (log_rv_pred_good - log_rv_true) ** 2
        b = (log_rv_pred_bad - log_rv_true) ** 2
        dm, pv = diebold_mariano(a, b)
        assert isinstance(dm, float) and isinstance(pv, float)

    def test_p_value_in_range(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        a = (log_rv_pred_good - log_rv_true) ** 2
        b = (log_rv_pred_bad - log_rv_true) ** 2
        _, pv = diebold_mariano(a, b)
        assert 0.0 <= pv <= 1.0

    def test_good_beats_bad_negative_stat(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        a = (log_rv_pred_good - log_rv_true) ** 2
        b = (log_rv_pred_bad - log_rv_true) ** 2
        dm, _ = diebold_mariano(a, b)
        assert dm < 0

    def test_identical_losses_zero_stat(self, log_rv_true, log_rv_pred_good):
        losses = (log_rv_pred_good - log_rv_true) ** 2
        dm, pv = diebold_mariano(losses, losses)
        assert np.isclose(dm, 0.0, atol=1e-6)
        assert np.isclose(pv, 1.0, atol=1e-6)

    def test_length_mismatch_raises(self, log_rv_true, log_rv_pred_good):
        a = (log_rv_pred_good - log_rv_true) ** 2
        with pytest.raises(ValueError, match="same length"):
            diebold_mariano(a, a[:-1])

    def test_too_short_raises(self):
        a, b = np.array([0.1, 0.2]), np.array([0.3, 0.4])
        with pytest.raises(ValueError):
            diebold_mariano(a, b, h=21)


class TestMincerZarnowitz:
    def test_perfect_forecast_efficient(self, log_rv_true):
        rv = np.exp(log_rv_true)
        res = mincer_zarnowitz(rv, rv)
        assert np.isclose(res["intercept"], 0.0, atol=1e-4)
        assert np.isclose(res["slope"], 1.0, atol=1e-4)
        assert res["r2"] > 0.99
        assert res["f_pvalue"] > 0.05   # H0: efficient cannot be rejected

    def test_biased_forecast_rejected(self, log_rv_true):
        rv_true = np.exp(log_rv_true)
        rv_pred = rv_true * 2.0 + 0.05
        assert mincer_zarnowitz(rv_pred, rv_true)["f_pvalue"] < 0.05

    def test_keys(self, log_rv_true, log_rv_pred_good):
        res = mincer_zarnowitz(np.exp(log_rv_pred_good), np.exp(log_rv_true))
        assert set(res) == {"intercept", "slope", "r2", "f_stat", "f_pvalue", "n"}

    def test_length_mismatch_raises(self, log_rv_true):
        rv = np.exp(log_rv_true)
        with pytest.raises(ValueError, match="same length"):
            mincer_zarnowitz(rv[:-1], rv)


class TestCompareAllModels:
    def test_requires_surface_alpha_key(self, log_rv_true, log_rv_pred_good):
        with pytest.raises(ValueError, match="surface_alpha"):
            compare_all_models({"har": log_rv_pred_good}, log_rv_true)

    def test_surface_alpha_not_in_output(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        res = compare_all_models(
            {"surface_alpha": log_rv_pred_good, "har": log_rv_pred_bad}, log_rv_true
        )
        assert "surface_alpha" not in res and "har" in res

    def test_result_keys(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        res = compare_all_models(
            {"surface_alpha": log_rv_pred_good, "har": log_rv_pred_bad}, log_rv_true
        )
        assert set(res["har"]) == {"dm_stat", "p_value", "significant", "sa_better"}

    def test_sa_better_when_good(self, log_rv_true, log_rv_pred_good, log_rv_pred_bad):
        res = compare_all_models(
            {"surface_alpha": log_rv_pred_good, "har": log_rv_pred_bad}, log_rv_true
        )
        assert res["har"]["sa_better"] is True
