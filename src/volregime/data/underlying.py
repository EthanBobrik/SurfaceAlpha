import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def fetch_underlying(tickers, start, end, cache_dir=None):
    """
    Download daily OHLCV + Adj close for all tickers via yfinance

    Args:
        tickers: list of yfinance tickers
        start: start date string 'YYYY-MM-DD' (should be padded by ~252 days for MA warmup)
        end: end date string 'YYYY-MM-DD'
        cache_dir: if provided, check foir cached parquets before downloading

    Returns:
        dict of {ticker: DataFrame} with columns [open, high, low, close, adj_close, volume]
    """
    results = {}
    failed =[]

    if cache_dir:
        cache_dir = Path(cache_dir)
        for ticker in tickers:
            cache_path = cache_dir / f"{ticker}.parquet"
            if cache_path.exists():
                df = pd.read_parquet(cache_path)
                if df['date'].min() <= pd.Timestamp(start).date() and df['date'].max() >= pd.Timestamp(end).date():
                    logger.info('Cache hit for %s', ticker)
                    results[ticker] = df

    tickers_to_fetch = [t for t in tickers if t not in results]

    if tickers_to_fetch:
        logger.info("Downloading %d tickers form yfinance: %s", len(tickers_to_fetch), tickers_to_fetch)

        raw = yf.download(tickers_to_fetch, start=start, end=end, group_by='ticker', auto_adjust=False)
        for ticker in tickers_to_fetch:
            try:
                if len(tickers_to_fetch) == 1:
                    df = raw.copy()
                else:
                    df = raw[ticker].copy()

                if isinstance(df.columns, pd.MultiIndex):
                    metrics = ['open', 'high', 'low', 'close', 'adj close', 'volume']
                    new_cols = []
                    for c in df.columns:
                        if str(c[0]).lower() in metrics:
                            new_cols.append(str(c[0]).lower().replace(" ", "_"))
                        elif str(c[-1]).lower() in metrics:
                            new_cols.append(str(c[-1]).lower().replace(" ", "_"))
                        else:
                            new_cols.append(str(c[0]).lower().replace(" ", "_"))
                    df.columns = new_cols
                else:
                    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

                if 'adj_close' not in df.columns and 'adj close' in df.columns:
                    df = df.rename(columns={"adj close": 'adj_close'})

                df =df.reset_index()
                df = df.rename(columns={'Date':'date','date':'date'})
                df['date'] = pd.to_datetime(df['date']).dt.date

                df = df.dropna(subset=['close'])

                if len(df) == 0:
                    raise ValueError(f"No data returned for {ticker}")
                
                date_series = pd.to_datetime(pd.Series([d for d in df['date']]))
                gaps = date_series.diff().dt.days
                max_gap = gaps.max()
                if max_gap > 7:
                    logger.warning("%s has a %d-gap in price data", ticker, max_gap)
                
                results[ticker] = df

                if cache_dir:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(cache_dir / f'{ticker}.parquet', index=False)

            except Exception as e:
                logger.error("Failed to process %s: %s", ticker, e)
                failed.append(ticker)

    logger.info("Underlying fetch complete: %d succeded, %d failed %s", len(results), len(failed), failed if failed else "")

    return results, failed

def compute_log_returns(df):
    """
    Given an underlying DataFrame with 'adj_close' column, add a 'log_return' column
    """
    df = df.copy()
    df['log_return'] = np.log(df['adj_close']/ df['adj_close'].shift(1))
    return df


def build_spot_table(underlying: pd.DataFrame, source_underlying_dir=None) -> pd.DataFrame:
    """
    Price that option strikes were actually quoted against on each date.

    Option strikes are NOT restated after a split or dividend, so moneyness must use
    the price as it traded that day:
      - yfinance 'adj_close' is adjusted for dividends AND splits (wrong: SPY 2015 is ~17% low)
      - yfinance 'close' is still split-adjusted (wrong: AAPL before Aug-2020 is 4x low)
    The options source ships an unadjusted 'close' per ticker; it is used where it
    exists. For dates it does not cover, yfinance 'close' is un-split with the source's
    split coefficients (and left as-is after the source ends, which is right unless a
    later split occurred -- check_atm_moneyness will flag that).

    Args:
        underlying: [date, symbol, close, ...] from yfinance (auto_adjust=False)
        source_underlying_dir: folder of <ticker>.parquet with [date, close, split_coefficient]

    Returns:
        DataFrame [date, symbol, spot] with python-date 'date'
    """
    from pathlib import Path

    frames = []
    for symbol, yf_df in underlying.groupby('symbol'):
        yf_close = pd.Series(
            pd.to_numeric(yf_df['close'], errors='coerce').to_numpy(dtype='float64'),
            index=pd.to_datetime(yf_df['date']), name='yf',
        ).sort_index()
        yf_close = yf_close[~yf_close.index.duplicated()]
        spot = yf_close.copy()

        src_path = Path(source_underlying_dir) / f"{str(symbol).lower()}.parquet" if source_underlying_dir else None
        if src_path is not None and src_path.exists():
            src = pd.read_parquet(src_path)
            src.columns = [c.lower() for c in src.columns]
            src.index = pd.to_datetime(src['date'])
            src = src[~src.index.duplicated()].sort_index()
            if 'split_coefficient' in src.columns:
                coef = pd.to_numeric(src['split_coefficient'], errors='coerce').astype('float64')
                coef = coef.fillna(1.0).replace(0.0, 1.0)
                # product of the split ratios that happen strictly AFTER each date
                later_splits = (coef[::-1].cumprod()[::-1] / coef).reindex(spot.index).bfill().fillna(1.0)
                spot = spot * later_splits
            if 'close' in src.columns:
                src_close = pd.to_numeric(src['close'], errors='coerce').astype('float64')
                spot = src_close.reindex(spot.index).combine_first(spot)
        else:
            logger.warning("No source underlying file for %s: falling back to yfinance close "
                           "(wrong before any split)", symbol)

        frames.append(pd.DataFrame({
            'date': spot.index.date, 'symbol': symbol, 'spot': spot.to_numpy(dtype='float64'),
        }))

    return pd.concat(frames, ignore_index=True).dropna(subset=['spot'])
