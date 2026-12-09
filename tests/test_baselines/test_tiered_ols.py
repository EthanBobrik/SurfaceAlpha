"""Tests for the HAR (+ implied vol) regression with fallbacks and the QLIKE level shift."""

import numpy as np
import pytest

from volregime.baselines.har_rv import HAR_IV_TIERS, HAR_TIERS, TieredOLS, qlike_level_shift
from volregime.evaluation.forecast_metrics import qlike


@pytest.fixture()
def panel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    y = 0.2 * X[:, 0] + 0.5 * X[:, 1] + 0.1 * X[:, 2] + 0.05 * X[:, 3] + 0.7 * X[:, 4] - 3.0 + rng.normal(0, 0.05, 2000)
    return X, y


class TestTieredOLS:
    def test_recovers_the_coefficients(self, panel):
        X, y = panel
        ols = TieredOLS(HAR_IV_TIERS).fit(X, y)
        np.testing.assert_allclose(ols.weights[0, :5], [0.2, 0.5, 0.1, 0.05, 0.7], atol=0.01)
        assert ols.intercepts[0] == pytest.approx(-3.0, abs=0.01)
        assert (ols.weights[0, 5:] == 0).all()                    # columns outside the tier are never used

    def test_the_intercept_only_tier_is_always_there(self):
        assert TieredOLS([(0, 1)]).tiers[-1] == ()
        assert TieredOLS(HAR_TIERS).tiers == [(0, 1, 2, 3), (1,), ()]

    def test_a_row_without_implied_vol_gets_the_har_forecast(self, panel):
        X, y = panel
        ols = TieredOLS(HAR_IV_TIERS).fit(X, y)
        row = X[:1].copy()
        row[0, 4] = np.nan
        har = TieredOLS(HAR_TIERS).fit(X, y)
        assert ols.predict(row)[0] == pytest.approx(har.predict(row)[0])
        assert ols.predict(row)[0] != pytest.approx(ols.predict(X[:1])[0])

    def test_fallback_chain_down_to_the_training_mean(self, panel):
        X, y = panel
        ols = TieredOLS(HAR_IV_TIERS).fit(X, y)
        row = X[:1].copy()
        row[0, [2, 4]] = np.nan                                    # no 63-day term, no implied vol
        assert ols.predict(row)[0] == pytest.approx(ols.weights[2, 1] * row[0, 1] + ols.intercepts[2])
        assert ols.predict(np.full((1, 8), np.nan))[0] == pytest.approx(y.mean())

    def test_every_row_gets_a_finite_forecast(self, panel):
        X, y = panel
        X = X.copy()
        X[np.random.default_rng(1).random(X.shape) < 0.2] = np.nan
        assert np.isfinite(TieredOLS(HAR_IV_TIERS).fit(X, y).predict(X)).all()

    def test_each_tier_is_fitted_on_its_own_complete_rows(self, panel):
        X, y = panel
        X = X.copy()
        X[:1000, 4] = np.nan                                       # implied vol missing in half the rows
        ols = TieredOLS(HAR_IV_TIERS).fit(X, y)
        only_complete = TieredOLS(HAR_IV_TIERS).fit(X[1000:], y[1000:])
        np.testing.assert_allclose(ols.weights[0], only_complete.weights[0])

    def test_a_tier_with_too_few_rows_is_skipped(self, panel):
        X, y = panel
        X = X.copy()
        X[:, 4] = np.nan                                           # no implied vol anywhere
        ols = TieredOLS(HAR_IV_TIERS).fit(X, y)
        assert not ols.usable[0] and ols.usable[1]
        np.testing.assert_allclose(ols.predict(X), TieredOLS(HAR_TIERS).fit(X, y).predict(X))

    def test_rows_with_a_missing_target_are_ignored(self, panel):
        X, y = panel
        y_missing = y.copy()
        y_missing[:500] = np.nan
        np.testing.assert_allclose(TieredOLS(HAR_IV_TIERS).fit(X, y_missing).weights,
                                   TieredOLS(HAR_IV_TIERS).fit(X[500:], y[500:]).weights)


class TestQlikeLevelShift:
    def test_zero_for_a_perfect_forecast(self):
        y = np.linspace(-4, -2, 50)
        assert qlike_level_shift(y, y) == pytest.approx(0.0)

    def test_it_is_the_qlike_optimal_constant(self):
        rng = np.random.default_rng(0)
        f = rng.normal(-3, 0.5, 5000)
        y = f + rng.standard_t(5, 5000) * 0.3                      # fat-tailed errors, as in the data
        c = qlike_level_shift(f, y)
        assert c > 0                                               # log-OLS forecasts sit below the mean variance
        best = qlike(f + c, y)
        assert best < qlike(f, y)
        assert best <= qlike(f + c + 0.02, y) and best <= qlike(f + c - 0.02, y)

    def test_gaussian_errors_give_the_error_variance(self):
        rng = np.random.default_rng(0)
        f = np.zeros(200_000)
        assert qlike_level_shift(f, rng.normal(0, 0.3, 200_000)) == pytest.approx(0.09, abs=0.005)
