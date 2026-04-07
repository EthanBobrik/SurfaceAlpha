"""Tests for baselines — HAR-RV and deep-TS models.

LSTMBaseline and GRUBaseline have a `drouput` typo in the nn.LSTM/GRU
constructor call, causing TypeError at instantiation. Those tests are
marked xfail(strict=True) so they document the bug and will turn green
once it is fixed.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from volregime.baselines.har_rv import HARRVBaseline


@pytest.fixture(scope="module")
def fitted_har():
    rng = np.random.default_rng(0)
    n   = 200
    rv  = pd.Series(np.abs(rng.normal(0.15, 0.03, n)))
    fwd = rv.shift(-1).ffill().values
    model = HARRVBaseline()
    model.fit(rv.values, fwd)
    return model, rv


class TestHARRVBaseline:
    def test_fit_sets_coef(self, fitted_har):
        model, _ = fitted_har
        assert model.coef_ is not None and len(model.coef_) == 3

    def test_fit_sets_intercept(self, fitted_har):
        model, _ = fitted_har
        assert model.intercept_ is not None

    def test_train_r2_in_range(self, fitted_har):
        model, _ = fitted_har
        assert -1.5 <= model.train_r2_ <= 1.0

    def test_predict_returns_float(self, fitted_har):
        model, _ = fitted_har
        p = model.predict(0.15, 0.14, 0.13)
        assert isinstance(p, float)

    def test_predict_non_negative(self, fitted_har):
        model, _ = fitted_har
        assert model.predict(0.0, 0.0, 0.0) >= 0.0

    def test_predict_series_length(self, fitted_har):
        model, rv = fitted_har
        assert len(model.predict_series(rv)) == len(rv)

    def test_predict_series_nan_warmup(self, fitted_har):
        model, rv = fitted_har
        preds = model.predict_series(rv)
        assert np.all(np.isnan(preds[:20]))
        assert np.all(~np.isnan(preds[20:]))

    def test_predict_series_non_negative(self, fitted_har):
        model, rv = fitted_har
        preds = model.predict_series(rv)
        valid = preds[~np.isnan(preds)]
        assert np.all(valid >= 0.0)


# ── Deep-TS baselines (previously fixed) ───────────────────────────────

def test_lstm_baseline_forward():
    from volregime.baselines.deep_ts import LSTMBaseline
    m   = LSTMBaseline(input_dim=8, hidden_dim=32, num_layers=2, dropout=0.0)
    out = m(torch.randn(2, 60, 8))
    assert out.shape == (2,)


def test_gru_baseline_forward():
    from volregime.baselines.deep_ts import GRUBaseline
    m   = GRUBaseline(input_dim=8, hidden_dim=32, num_layers=1, dropout=0.0)
    out = m(torch.randn(2, 60, 8))
    assert out.shape == (2,)
