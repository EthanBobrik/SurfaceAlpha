"""Tests for models/anchor.py — the fixed HAR + implied-vol forecast inside the model."""

import numpy as np
import pytest
import torch

from volregime.baselines.har_rv import HAR_IV_TIERS, TieredOLS, qlike_level_shift
from volregime.models.anchor import AnchorForecast


@pytest.fixture()
def panel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 8)).astype(np.float32)
    y = (0.3 * X[:, 0] + 0.4 * X[:, 1] + 0.6 * X[:, 4] - 3.0 + rng.normal(0, 0.3, 1500)).astype(np.float32)
    X[rng.random(1500) < 0.1, 4] = np.nan                          # some rows have no implied vol
    X[:3, 2] = np.nan                                              # a few have too little history
    return X, y


class TestAnchorForecast:
    def test_matches_the_numpy_regression(self, panel):
        X, y = panel
        anchor = AnchorForecast(qlike_level=False)
        anchor.fit(X, y)
        expected = TieredOLS(HAR_IV_TIERS).fit(X, y).predict(X)
        np.testing.assert_allclose(anchor(torch.from_numpy(X)).numpy(), expected, atol=1e-4)

    def test_qlike_level_adds_the_shift_to_every_row(self, panel):
        X, y = panel
        plain, shifted = AnchorForecast(qlike_level=False), AnchorForecast(qlike_level=True)
        plain.fit(X, y)
        shifted.fit(X, y)
        shift = qlike_level_shift(TieredOLS(HAR_IV_TIERS).fit(X, y).predict(X), y)
        assert shift > 0 and float(shifted.level_shift) == pytest.approx(shift, rel=1e-5)
        diff = shifted(torch.from_numpy(X)) - plain(torch.from_numpy(X))
        assert torch.allclose(diff, torch.full_like(diff, shift), atol=1e-5)

    def test_rows_with_missing_features_still_get_a_forecast(self, panel):
        X, y = panel
        anchor = AnchorForecast()
        anchor.fit(X, y)
        out = anchor(torch.full((4, 8), float("nan")))
        assert torch.isfinite(out).all() and torch.allclose(out, out[0].expand(4))   # the training-mean tier

    def test_is_fixed_not_trained(self, panel):
        X, y = panel
        anchor = AnchorForecast()
        anchor.fit(X, y)
        assert list(anchor.parameters()) == []
        assert not anchor(torch.from_numpy(X)).requires_grad

    def test_survives_a_checkpoint_round_trip(self, panel):
        X, y = panel
        anchor = AnchorForecast()
        anchor.fit(X, y)
        restored = AnchorForecast()
        assert not bool(restored.fitted)
        restored.load_state_dict(anchor.state_dict())
        assert bool(restored.fitted)
        x = torch.from_numpy(X)
        assert torch.equal(restored(x), anchor(x))

    def test_fit_uses_only_the_rows_it_is_given(self, panel):
        X, y = panel
        first, both = AnchorForecast(), AnchorForecast()
        first.fit(X[:700], y[:700])
        both.fit(X, y + np.where(np.arange(1500) >= 700, 5.0, 0.0).astype(np.float32))
        again = AnchorForecast()
        again.fit(X[:700], y[:700])
        assert torch.equal(first.weights, again.weights)
        assert not torch.allclose(first.intercepts, both.intercepts)
