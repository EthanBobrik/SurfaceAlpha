"""Shared pytest fixtures for the SurfaceAlpha test suite."""

import numpy as np
import pytest


# random seed

@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Seeded RNG — use in tests that need reproducible arrays."""
    return np.random.default_rng(42)


# Time-series arrays 

@pytest.fixture(scope="session")
def n() -> int:
    """Default sample size for metric tests (one year of daily obs)."""
    return 252


@pytest.fixture(scope="session")
def log_rv_true(rng, n) -> np.ndarray:
    """Synthetic log(RV) ground truth: centred around log(0.15) ≈ -1.9."""
    return rng.normal(loc=-1.9, scale=0.4, size=n)


@pytest.fixture(scope="session")
def log_rv_pred_good(log_rv_true, rng) -> np.ndarray:
    """Good forecast: truth + small Gaussian noise."""
    return log_rv_true + rng.normal(0.0, 0.05, size=len(log_rv_true))


@pytest.fixture(scope="session")
def log_rv_pred_bad(rng, n) -> np.ndarray:
    """Bad forecast: pure noise unrelated to truth."""
    return rng.normal(loc=-1.9, scale=0.8, size=n)


@pytest.fixture(scope="session")
def daily_returns(rng, n) -> np.ndarray:
    """Synthetic daily log-returns with mild positive drift."""
    return rng.normal(loc=0.0004, scale=0.012, size=n)


@pytest.fixture(scope="session")
def equity_curve(daily_returns) -> np.ndarray:
    """Cumulative product equity starting at 1.0."""
    return np.cumprod(1 + daily_returns)


@pytest.fixture(scope="session")
def weights(rng, n) -> np.ndarray:
    """Synthetic position weights in [0, 1.5]."""
    return np.clip(rng.normal(0.8, 0.3, size=n), 0.0, 1.5)


# Classification arrays 

@pytest.fixture(scope="session")
def tail_true(rng, n) -> np.ndarray:
    """Binary tail-risk labels (~15% positive rate)."""
    return rng.binomial(1, 0.15, size=n).astype(np.float64)


@pytest.fixture(scope="session")
def tail_prob_good(tail_true, rng) -> np.ndarray:
    """Calibrated tail probabilities — noisy version of the true labels."""
    base = tail_true * 0.6 + 0.07
    noise = rng.normal(0.0, 0.05, size=len(tail_true))
    return np.clip(base + noise, 0.0, 1.0)


@pytest.fixture(scope="session")
def regime_true(rng, n) -> np.ndarray:
    """Synthetic regime labels in {0,..,5} with realistic frequencies."""
    probs = [0.30, 0.15, 0.15, 0.10, 0.20, 0.10]
    return rng.choice(6, size=n, p=probs)


@pytest.fixture(scope="session")
def regime_probs(regime_true, rng) -> np.ndarray:
    """Softmax-like regime probabilities — concentrated near the true regime."""
    n = len(regime_true)
    logits = rng.normal(-1.0, 0.3, size=(n, 6))
    # Boost the true class
    for i, k in enumerate(regime_true):
        logits[i, k] += 2.0
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)
