"""
Loaders shared by the backtest and ablation scripts.
"""
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

KEYS = ['date', 'symbol']


def load_predictions(pred_dir: str | Path, with_baselines: bool = False) -> pd.DataFrame:
    """
    Concatenate fold_*_test_preds.parquet (adds a 'fold' column).

    With with_baselines=True the fold_*_baseline_preds.parquet columns
    (persistence, har_rv, ...) are merged in on (date, symbol, fold).
    """
    pred_dir = Path(pred_dir)

    def _load(pattern: str) -> pd.DataFrame:
        files = sorted(pred_dir.glob(pattern), key=lambda f: int(f.stem.split('_')[1]))
        if not files:
            return pd.DataFrame()
        return pd.concat(
            [pd.read_parquet(f).assign(fold=int(f.stem.split('_')[1])) for f in files],
            ignore_index=True,
        )

    preds = _load('fold_*_test_preds.parquet')
    if preds.empty:
        raise FileNotFoundError(f'No fold_*_test_preds.parquet files in {pred_dir}')
    preds['date'] = pd.to_datetime(preds['date'])

    if with_baselines:
        base = _load('fold_*_baseline_preds.parquet')
        if base.empty:
            raise FileNotFoundError(f'No fold_*_baseline_preds.parquet files in {pred_dir}')
        base['date'] = pd.to_datetime(base['date'])
        base = base.drop(columns=['target_rv'], errors='ignore')
        preds = preds.merge(base, on=KEYS + ['fold'], how='inner', validate='one_to_one')

    return preds.sort_values(KEYS).reset_index(drop=True)


def baseline_columns(preds: pd.DataFrame, distinct: bool = False) -> list[str]:
    """Names of the baseline forecast columns present in a merged predictions frame.

    distinct=True leaves out the columns that repeat another forecast: the *_adj columns
    (the same forecast plus a constant) and har_rv_pooled (the pre-V6 HAR). Use it for
    equal-weight combinations, which would otherwise count HAR several times.
    """
    known = ['persistence', 'har_rv', 'har_rv_adj', 'har_rv_pooled', 'har_iv', 'har_iv_adj',
             'garch', 'egarch', 'boosting', 'deep_ts_lstm', 'deep_ts_gru', 'deep_ts_tcn']
    copies = {'har_rv_adj', 'har_iv_adj', 'har_rv_pooled'}
    return [c for c in known if c in preds.columns and not (distinct and c in copies)]


def load_ohlcv(raw_dir: str | Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Load per-symbol OHLCV parquet files, indexed by datetime."""
    raw_dir = Path(raw_dir)
    out: dict[str, pd.DataFrame] = {}
    for sym in dict.fromkeys(list(symbols) + ['SPY']):   # SPY is needed for macro regime signals
        path = raw_dir / 'underlying' / f'{sym}.parquet'
        if not path.exists():
            logger.warning('OHLCV not found for %s at %s - skipping', sym, path)
            continue
        df = pd.read_parquet(path)
        if 'date' in df.columns:
            df = df.set_index('date')
        df.index = pd.to_datetime(df.index)
        out[sym] = df.sort_index()
    return out


def load_vix(raw_dir: str | Path, vix_path: str | Path | None = None) -> pd.Series | None:
    """
    VIX close indexed by datetime.

    Order of preference: an explicit path, raw/underlying/^VIX.parquet, then the
    'vix' column of raw/market_state.parquet (which the data pipeline always writes).
    """
    raw_dir = Path(raw_dir)
    candidates = [Path(vix_path)] if vix_path else [raw_dir / 'underlying' / '^VIX.parquet']
    for path in candidates:
        if path.exists():
            df = pd.read_parquet(path)
            if 'date' in df.columns:
                df = df.set_index('date')
            df.index = pd.to_datetime(df.index)
            return df['close'].sort_index().dropna()

    ms_path = raw_dir / 'market_state.parquet'
    if ms_path.exists():
        ms = pd.read_parquet(ms_path, columns=['date', 'vix'])
        series = pd.Series(ms['vix'].values, index=pd.to_datetime(ms['date']), name='vix')
        return series.sort_index().dropna()
    return None
