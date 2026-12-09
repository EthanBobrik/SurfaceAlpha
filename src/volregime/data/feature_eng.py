import numpy as np
import pandas as pd
import logging
from dotenv import load_dotenv
import yaml

load_dotenv()



logger = logging.getLogger(__name__)

def build_returns_features(underlying_df, returns_config):
    """
    Per-day returns features for a whole price history (one symbol).

    Args:
        underlying_df: underlying rows sorted ascending by date, with 'log_return'
            (and 'spy_return' if rolling beta is enabled)
        returns_config: the data.yaml returns section

    Returns:
        numpy array of shape (T, F_ret), one row per input row. Rolling features use
        only that row and earlier ones; where the rolling window is not full yet the
        value is 0 (realised vol, beta) or "no jump".
    """
    features_config = returns_config['features']
    log_return = underlying_df['log_return'].reset_index(drop=True).astype('float64')

    columns = []

    # log returns
    if features_config.get("log_returns", True):
        columns.append(log_return.to_numpy())

    # realized volatility: sqrt of the sum of squared returns over the window
    for rv_w in features_config.get('realized_vol_windows', [5, 10, 21]):
        rv = np.sqrt((log_return ** 2).rolling(rv_w).sum())
        columns.append(rv.fillna(0.0).to_numpy())

    # jump indicator
    if features_config.get('jump_indicator', True):
        threshold_sigma = features_config.get('jump_threshold_sigma', 2.5)
        rolling_std = log_return.rolling(21).std().fillna(999.0)   # no jumps if insufficient data
        columns.append((log_return.abs() > threshold_sigma * rolling_std).to_numpy(dtype=np.float32))

    # rolling beta to SPY: cov(asset, spy) / var(spy) over the trailing window
    if features_config.get('rolling_beta', False):
        beta_window = features_config.get('rolling_beta_window', 60)
        if 'spy_return' in underlying_df.columns:
            spy = underlying_df['spy_return'].reset_index(drop=True).astype('float64')
            variance = spy.rolling(beta_window).var(ddof=0)
            beta = log_return.rolling(beta_window).cov(spy) / variance.where(variance > 0)
            columns.append(beta.fillna(0.0).to_numpy())
        else:
            # no SPY data available, fill with zeros
            columns.append(np.zeros(len(log_return)))

    return np.stack(columns, axis=1).astype(np.float32)   # (T, F_ret)


def build_returns_tensor(underlying_df, returns_config):
    """
    Build the returns feature tensor for one (date, symbol)

    underlying_df: DataFrame of underlying OHLCV for the TRAILING L days,
            sorted ascending by date, with log_return already computed.
            Rolling features are computed inside the rows passed in, so pass more
            than L rows of history to get full rolling windows for the early rows.
    returns_config: the data.yaml returns section

    Returns:
        numpy array of shape (L, F_ret) where F_ret = number of enabled features
    """
    L = returns_config['lookback_window'] # 60
    if len(underlying_df) < L:
        raise ValueError(f"underlying_df must have at least {L} rows")
    return build_returns_features(underlying_df, returns_config)[-L:]

def build_vol_history_vector(vol_history_row):
    """
    Extract the vol-history feature vector for one (date, symbol).

    Args:
        vol_history_row: single row (Series or dict) from the vol_history features DataFrame.
            Must contain the computed feature columns:
            iv_rank, hv_rank, vol_risk_premium,
            iv_momentum_short, iv_momentum_medium,
            hv_momentum_short, hv_momentum_medium,
            days_since_iv_year_high, days_since_iv_year_low,
            days_since_hv_year_high, days_since_hv_year_low
    
    Returns:
        numpy array of shape (F_vh,) - about 11 features
    """
    feature_cols = [
        "iv_rank", "hv_rank", "vol_risk_premium",
        "iv_momentum_short", "iv_momentum_medium",
        "hv_momentum_short", "hv_momentum_medium",
        "days_since_iv_year_high", "days_since_iv_year_low",
        "days_since_hv_year_high", "days_since_hv_year_low",
    ]

    values = []
    for col in feature_cols:
        val = vol_history_row.get(col, np.nan)
        values.append(float(val) if val is not None else np.nan)

    return np.array(values, dtype=np.float32) # shape: (11,)

# market-state features in the order build_market_state_vector emits them: (name, on by default)
MARKET_STATE_FEATURES = (
    ("vix", True), ("spy_return", True), ("risk_free_rate", False),
    ("spy_pct_from_ma200", False), ("spy_adx14", False), ("spy_atr_ratio", False),
)


def market_state_feature_names(config_market_state) -> list[str]:
    """Names of the values build_market_state_vector returns for this config, in order."""
    return [name for name, default in MARKET_STATE_FEATURES if config_market_state.get(name, default)]


def build_market_state_vector(market_state_row, config_market_state):
    """
    Extract market state features for one date.

    Args:
        market_state_row: single row from market_state DataFrame
        config_market_state: market_state section from data.yaml

    Returns:
        numpy array of shape (F_mkt,) — 2-3 features
    """
    values = []
    if config_market_state.get('vix', True):
        values.append(float(market_state_row.get('vix', 0.0)))
    if config_market_state.get('spy_return', True):
        values.append(float(market_state_row.get('spy_return', 0.0)))
    if config_market_state.get('risk_free_rate', False):
        values.append(float(market_state_row.get('risk_free_rate', 0.0)))
    if config_market_state.get('spy_pct_from_ma200', False):
        values.append(float(market_state_row.get('spy_pct_from_ma200', 0.0)))
    if config_market_state.get('spy_adx14', False):
        values.append(float(market_state_row.get('spy_adx14', 25.0)) / 100.0)  # normalize 0-100 → 0-1
    if config_market_state.get('spy_atr_ratio', False):
        values.append(float(market_state_row.get('spy_atr_ratio', 1.0)))

    return np.array(values, dtype=np.float32)

    
