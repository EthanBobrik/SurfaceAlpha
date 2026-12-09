"""
Heterogeneous Autoregressive model of Realized Volatility (Corsi 2009).
RV_{t+h} = c + β_d·RV_t + β_w·RV_{t-5:t} + β_m·RV_{t-21:t} + ε
Simple OLS — deceptively strong benchmark.
"""

from sklearn.linear_model import LinearRegression
import numpy as np 
import pandas as pd
from sklearn.metrics import r2_score

class HARRVBaseline:
    """Heterogeneours Autoregressive RV: regress forward RV on daily, weekly, monthly trailing RV."""
    def __init__(self):
        self.reg = LinearRegression()
        self.coef_ = None
        self.intercept_ = None
        self.train_r2_ = None

    def _build_features(self, rv_series: np.ndarray | pd.Series) -> np.ndarray:
        s = pd.Series(rv_series) if not isinstance(rv_series, pd.Series) else rv_series
        rv_1d = s.to_numpy()
        rv_5d = s.rolling(5, min_periods=1).mean().to_numpy()
        rv_21d = s.rolling(21, min_periods=1).mean().to_numpy()
        return np.stack([rv_1d, rv_5d, rv_21d], axis=1)

    def fit(self, rv_series: np.ndarray, forward_rv:np.ndarray) -> None:
        """
        Args:
            rv_series:  1-D trailing realized vol, length N.
            forward_rv: 1-D forward realized vol targets, length N.
        """
        X = self._build_features(rv_series)[20:]
        y = forward_rv[20:]
        self.reg.fit(X,y)
        self.coef_ = self.reg.coef_
        self.intercept_ = self.reg.intercept_
        self.train_r2_ = r2_score(y, self.reg.predict(X))

    def predict(self, rv_1d: float, rv_5d: float, rv_21d: float) -> float:
        pred = self.reg.predict([[rv_1d,rv_5d,rv_21d]])[0]
        return float(max(pred,0.0))

    def predict_series(self,rv_series: np.ndarray) -> np.ndarray:
        """First 20 values will be NaN (insufficient warmup history)."""
        X = self._build_features(rv_series)
        preds = np.clip(self.reg.predict(X), 0.0, None)
        result = np.full(len(rv_series), np.nan, dtype = np.float32)
        result[20:] = preds[20:].astype(np.float32)
        return result



# ── HAR on the per-symbol trailing realised-vol terms, optionally with implied vol ──
# Columns are positions in data.surface_factors.ANCHOR_COLUMNS:
#   0 log_rv5, 1 log_rv21, 2 log_rv63, 3 abs_r1, 4 log_iv21, 5 term_slope, 6 skew, 7 fly
HAR_TIERS = ((0, 1, 2, 3), (1,), ())
HAR_IV_TIERS = ((0, 1, 2, 3, 4),) + HAR_TIERS


class TieredOLS:
    """
    Linear regression that uses the richest set of columns a row has complete.

    `tiers` lists column sets from richest to poorest; the empty set (the intercept
    alone) is always the last one. Each tier is fitted on the training rows where its
    columns are finite, and a row is predicted by the first tier whose columns it has.
    So a sample with no implied vol still gets a forecast (plain HAR), and one with
    too little history gets the 21-day term or the training mean.
    """

    def __init__(self, tiers=HAR_IV_TIERS):
        tiers = [tuple(int(c) for c in t) for t in tiers]
        if () not in tiers:
            tiers.append(())
        self.tiers = tiers
        self.weights = None      # (n_tiers, n_features), zero outside a tier's columns
        self.intercepts = None   # (n_tiers,)
        self.usable = None       # (n_tiers,) False where a tier had too few training rows

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TieredOLS":
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.weights = np.zeros((len(self.tiers), X.shape[1]))
        self.intercepts = np.zeros(len(self.tiers))
        self.usable = np.zeros(len(self.tiers), dtype=bool)
        for i, cols in enumerate(self.tiers):
            cols = list(cols)
            rows = np.isfinite(y) & np.isfinite(X[:, cols]).all(axis=1)
            if rows.sum() < 10 * (len(cols) + 1):
                continue
            design = np.column_stack([X[rows][:, cols], np.ones(int(rows.sum()))])
            coef = np.linalg.lstsq(design, y[rows], rcond=None)[0]
            self.weights[i, cols], self.intercepts[i], self.usable[i] = coef[:-1], coef[-1], True
        if not self.usable[-1]:
            raise ValueError("TieredOLS.fit needs at least 10 rows with a finite target")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.full(len(X), np.nan)
        for i in reversed(range(len(self.tiers))):          # poorest first, richer tiers overwrite
            if not self.usable[i]:
                continue
            cols = list(self.tiers[i])
            rows = np.isfinite(X[:, cols]).all(axis=1)
            out[rows] = X[rows][:, cols] @ self.weights[i, cols] + self.intercepts[i]
        return out


def qlike_level_shift(pred_log_rv: np.ndarray, target_log_rv: np.ndarray) -> float:
    """
    The constant to add to a log-vol forecast so that its VARIANCE forecast is unbiased.

    A regression in logs forecasts the mean of log RV, which is below the log of the
    mean variance (Jensen), and QLIKE punishes forecasts that are too low. For a
    forecast f + c the QLIKE-optimal c is  0.5 * log(mean(RV^2 / exp(2 f))).
    """
    resid = np.asarray(target_log_rv, dtype=np.float64) - np.asarray(pred_log_rv, dtype=np.float64)
    resid = resid[np.isfinite(resid)]
    return float(0.5 * np.log(np.mean(np.exp(2.0 * resid))))
