"""
Statistical tests for forecast comparison.

diebold_mariano:
    Tests H0 = equal predictive accuracy between model A and model B.
    A negative DM statistic with p < 0.05 means A significantly beats B.
    Uses Newey-West HAC variance to account for autocorrelated loss differentials
    (important when forecast horizon h > 1 day, as here with h=21).

mincer_zarnowitz:
    OLS regression of true_rv on (1, predicted_rv).
    Efficient forecast: intercept ~ 0, slope ~ 1, R² as high as possible.
    Returns slope, intercept, R², and F-stat for H0: (intercept=0, slope=1).
    A SMALL F p-value rejects that null, i.e. the forecast is NOT calibrated.

diebold_mariano_panel:
    DM test for a (date x symbol) panel. Averages the loss differential across
    symbols on each date first, so cross-sectional correlation does not inflate
    the sample size.

block_bootstrap_sharpe_diff:
    Paired circular block bootstrap for the difference between two Sharpe ratios.
"""

from volregime.evaluation.forecast_metrics import qlike
import numpy as np
import pandas as pd
import statsmodels.api as sm


def per_sample_qlike(log_rv_pred: np.ndarray, log_rv_true: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE (same definition as forecast_metrics.qlike, not averaged)."""
    p = np.asarray(log_rv_pred, dtype=np.float64)
    t = np.asarray(log_rv_true, dtype=np.float64)
    return 2.0 * p + np.exp(2.0 * (t - p))


def per_sample_log_mse(log_rv_pred: np.ndarray, log_rv_true: np.ndarray) -> np.ndarray:
    """Per-observation squared error in log-RV space."""
    return (np.asarray(log_rv_pred, dtype=np.float64) - np.asarray(log_rv_true, dtype=np.float64)) ** 2


def diebold_mariano(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    h: int = 21,
) -> tuple[float, float]:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy.

    Args:
        losses_a: per-sample loss values for model A (e.g. QLIKE per date)
        losses_b: per-sample loss values for model B
        h:        forecast horizon in periods (21 for 21-day ahead RV).
                  Used to set Newey-West lag order to correct for MA(h-1)
                  autocorrelation in the loss differential series.

    Returns:
        dm_stat:  test statistic (negative → A better than B)
        p_value:  two-sided p-value (reject H0 of equal accuracy if p < 0.05)

    Interpretation:
        dm_stat < 0, p < 0.05  → model A is significantly better than B
        dm_stat > 0, p < 0.05  → model B is significantly better than A

    Implementation note:
        We fit a constants-only OLS on the loss differential d = losses_a - losses_b,
        then extract the Newey-West HAC standard error for the intercept (which equals
        the mean of d). This is the standard approach and gives us the correct
        t-statistic with proper autocorrelation-robust inference.
    """
    a = np.asarray(losses_a, dtype=np.float64)
    b = np.asarray(losses_b, dtype=np.float64)

    if len(a) != len(b):
        raise ValueError(f"Loss arrays must have the same length: {len(a)} vs {len(b)}")
    if len(a) < h + 1:
        raise ValueError(f"Need at least h+1={h+1} observations, got {len(a)}")

    d = a - b  # loss differential series
    if np.allclose(d, 0.0, atol=1e-12):
        return 0.0, 1.0

    # OLS of d on a constant -> intercept = mean(d), residuals = d - mean(d)
    # Using HAC (Newey-West) covariance with nlags = h-1, as per the original paper.
    # statsmodels uses the Bartlett kernel by default.
    ones = np.ones((len(d), 1))
    model = sm.OLS(d, ones)
    res = model.fit(cov_type='HAC', cov_kwds={'maxlags': h - 1, 'use_correction': True})

    dm_stat = float(res.tvalues[0])
    p_value = float(res.pvalues[0])   # two-sided by default in statsmodels

    if np.isnan(dm_stat) or np.isnan(p_value):
        return 0.0, 1.0

    return dm_stat, p_value


def diebold_mariano_panel(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    dates: np.ndarray,
    h: int = 21,
) -> tuple[float, float]:
    """
    Diebold-Mariano test for panel forecasts (several symbols per date).

    The per-sample loss differential is averaged across symbols within each date,
    giving one observation per date, and the usual HAC test is run on that daily
    series. Treating every (date, symbol) row as independent would overstate
    significance because symbols share the same market shocks.

    Returns (dm_stat, p_value); negative dm_stat means A has the lower loss.
    """
    a = np.asarray(losses_a, dtype=np.float64)
    b = np.asarray(losses_b, dtype=np.float64)
    if not (len(a) == len(b) == len(dates)):
        raise ValueError("losses_a, losses_b and dates must have the same length")
    daily = pd.Series(a - b).groupby(pd.Index(pd.to_datetime(np.asarray(dates)))).mean().sort_index()
    return diebold_mariano(daily.values, np.zeros(len(daily)), h=h)


def block_bootstrap_sharpe_diff(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    block_len: int = 21,
    n_boot: int = 5000,
    ann_factor: int = 252,
    seed: int = 0,
) -> dict[str, float]:
    """
    Paired circular block bootstrap for Sharpe(a) - Sharpe(b).

    Both return series are resampled with the SAME blocks, which preserves their
    correlation (two overlays on the same assets are highly correlated, so the
    difference is far better determined than either Sharpe on its own).

    Returns dict with sharpe_a, sharpe_b, diff, ci_low, ci_high (95% percentile
    interval for the difference) and a two-sided p_value for H0: diff = 0.
    """
    a = np.asarray(returns_a, dtype=np.float64)
    b = np.asarray(returns_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Return arrays must have the same length: {len(a)} vs {len(b)}")
    n = len(a)
    if n < 2 * block_len:
        raise ValueError(f"Need at least {2 * block_len} observations, got {n}")

    def _sharpe(x: np.ndarray) -> np.ndarray:
        sd = x.std(axis=-1)
        return np.where(sd > 0, x.mean(axis=-1) / np.where(sd > 0, sd, 1.0) * np.sqrt(ann_factor), 0.0)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block_len)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    diffs = _sharpe(a[idx]) - _sharpe(b[idx])

    sa, sb = float(_sharpe(a)), float(_sharpe(b))
    p_two_sided = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return {
        'sharpe_a': round(sa, 4),
        'sharpe_b': round(sb, 4),
        'diff': round(sa - sb, 4),
        'ci_low': round(float(np.percentile(diffs, 2.5)), 4),
        'ci_high': round(float(np.percentile(diffs, 97.5)), 4),
        'p_value': round(min(1.0, p_two_sided), 4),
    }


def mincer_zarnowitz(
    rv_pred: np.ndarray,
    rv_true: np.ndarray,
) -> dict[str, float]:
    """
    Mincer-Zarnowitz (1969) regression for forecast efficiency.

    Runs OLS:  rv_true = α + β * rv_pred + ε

    An efficient, unbiased forecast satisfies: α = 0 and β = 1.
    The F-statistic tests this joint restriction.

    Args:
        rv_pred: model predictions (can be in log or raw space, but must be consistent)
        rv_true: realised values (same space as rv_pred)

    Returns:
        dict with:
            intercept:  α
            slope:      β  (should be ~1 for an efficient forecast)
            r2:         R² of the regression
            f_stat:     F-statistic for joint H0: α=0, β=1
            f_pvalue:   p-value of the F-test (small → forecast is biased/inefficient)
            n:          number of observations
    """
    p = np.asarray(rv_pred, dtype=np.float64)
    t = np.asarray(rv_true, dtype=np.float64)

    if len(p) != len(t):
        raise ValueError(f"Arrays must have the same length: {len(p)} vs {len(t)}")

    # perfect forecast edge case
    if np.allclose(p, t, atol=1e-10):
        return {
            'intercept': 0.0, 'slope': 1.0, 'r2': 1.0,
            'f_stat': 0.0, 'f_pvalue': 1.0, 'n': int(len(p))
        }

    X = sm.add_constant(p)   # shape (N, 2): [1, rv_pred]
    res = sm.OLS(t, X).fit()

    intercept = float(res.params[0])
    slope = float(res.params[1])
    r2 = float(res.rsquared)

    # F-test for joint restriction: intercept=0, slope=1
    # R_matrix selects [intercept, slope], q_vector is [0, 1]
    hypotheses = '(const = 0), (x1 = 1)'
    try:
        f_test = res.f_test(hypotheses)
        f_stat = float(f_test.fvalue.item() if hasattr(f_test.fvalue, 'item') else f_test.fvalue)
        f_pvalue = float(f_test.pvalue.item() if hasattr(f_test.pvalue, 'item') else f_test.pvalue)
    except Exception:
        # Fallback if F-test fails (e.g. singular matrix or zero residuals)
        f_stat, f_pvalue = 0.0, 1.0

    return {
        'intercept': round(intercept, 6),
        'slope': round(slope, 6),
        'r2': round(r2, 6),
        'f_stat': round(f_stat, 4),
        'f_pvalue': round(f_pvalue, 6),
        'n': int(len(p)),
    }

def compare_all_models(
    predictions: dict[str, np.ndarray],
    log_rv_true: np.ndarray,
    h: int = 21
) -> dict[str, dict]:
    """
    Run DM tests between every model and the 'surface_alpha' model.

    Args:
        predictions:  {model_name: log_rv_pred array}
        log_rv_true:  true log(RV) values

    Returns:
        {baseline_name: {"dm_stat": float, "p_value": float, "significant": bool}}
    """
    if 'surface_alpha' not in predictions:
        raise ValueError("predictions must contain a 'surface_alpha' key.")

    sa_pred = predictions['surface_alpha']
    sa_losses = np.array([
        qlike(np.array([sa_pred[i]]), np.array([log_rv_true[i]])) for i in range(len(sa_pred))
    ])

    results = {}
    for name, pred in predictions.items():
        if name == 'surface_alpha':
            continue
        b_losses = np.array([
            qlike(np.array([pred[i]]), np.array([log_rv_true[i]])) for i in range(len(pred))
        ])
        dm_stat, p_val = diebold_mariano(sa_losses, b_losses, h=h)
        results[name] = {
            'dm_stat': round(dm_stat,4),
            'p_value': round(p_val, 6),
            'significant': p_val < 0.05,
            'sa_better': dm_stat < 0 and p_val < 0.05
        }

    return results