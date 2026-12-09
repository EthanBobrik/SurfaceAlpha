import pandas as pd
import logging

logger = logging.getLogger(__name__)

def standardize_call_put(df):
    """Normalize call_put column to 'C' / 'P' (accepts "Call"/"Put", "C"/"P", any case)."""
    df = df.copy()
    first = df['call_put'].astype(str).str.strip().str.upper().str[:1]

    # drop rows that didn't map
    bad_rows = ~first.isin(['C', 'P'])
    if bad_rows.any():
        logger.warning("Dropped %d rows with invalid call_put values", bad_rows.sum())
        df, first = df[~bad_rows], first[~bad_rows]
    df['call_put'] = first
    return df

def rename_iv_column(df):
    """Rename IV column to iv"""
    if 'vol' in df.columns and "iv" not in df.columns:
        df = df.rename(columns={'vol': 'iv'})
    return df
    
def filter_quality(df, filters_config):
    """
    Apply all quality/liquidity filters from data.yaml filters section.

    Args:
        df: DataFrame with columns [bid, ask, iv, delta,...]
        filters_config: dict with keys min_bid, max_spread_pct, min_iv, max_iv, min_delta_abs, max_delta_abs

    Returns:
        filtered DataFrame
    """
    n_before = len(df)

    # bid must be positive and above minimum
    df = df[df['bid'] >= filters_config['min_bid']]

    # ask must be >= bid
    df = df[df['ask'] >= df['bid']]

    # iv bounds
    df = df[df['iv'] >= filters_config['min_iv']]
    df = df[df['iv'] <= filters_config['max_iv']]

    # bid-ask spread: (ask-bid)/midpoint
    midpoint = (df['ask'] + df['bid']) / 2
    spread_pct = (df['ask'] - df['bid']) / midpoint
    df = df[spread_pct <= filters_config['max_spread_pct']]

    # delta bounds (absolute value)
    df = df[df['delta'].abs() >= filters_config['min_delta_abs']]
    df = df[df['delta'].abs() <= filters_config['max_delta_abs']]

    n_after =len(df)
    logger.info("Quality filter: %d -> %d rows (droped %d, %.1f%%)",
                n_before, n_after, n_before-n_after, 100 * (n_before- n_after) / max(n_before, 1))
    return df

def filter_maturity(df, min_days, max_days):
    """
    Filter by time to maturity
    requires 'tau' column already computed (expiration - date)/365.
    """
    min_tau = min_days / 365
    max_tau = max_days / 365

    n_before = len(df)
    df = df[(df['tau'] >= min_tau) & (df['tau'] <= max_tau)]
    logger.info("Maturity filter [%d,%d] days: %d -> %d rows", min_days, max_days, n_before, len(df))
    return df

def filter_moneyness(df, moneyness_min, moneyness_max):
    """
    Filter by moneyness = strike / spot.
    Requires 'moneyness' column already computed (after underlying join).
    """
    n_before = len(df)
    df = df[(df["moneyness"] >= moneyness_min) & (df["moneyness"] <= moneyness_max)]
    logger.info("Moneyness filter [%.2f, %.2f]: %d → %d rows",
                moneyness_min, moneyness_max, n_before, len(df))
    return df

def detect_obs_frequency(dates_series):
    """
    Given a sorted series of dates for a single symbol, classify observation frequency.

    Returns: "daily", "mwf", or "weekly"
    """
    if len(dates_series) <2:
        return "unknown"
    
    dates = pd.to_datetime(pd.Series(sorted(dates_series.unique())))
    gaps = dates.diff().dt.days.dropna()
    median_gap = gaps.median()

    if median_gap <= 1.5:
        return 'daily'
    elif median_gap <= 3.0:
        return 'mwf'
    else:
        return 'weekly'

def detect_gaps(dates_for_symbol, full_trading_calendar, max_gap_days, policy):
    """
    Find missing dates for a symbol

    Args:
        dates_for_symbol: set of dates where data exists
        full_tading_calendar: lsit of all trading days in the period
        max_gap_days: gaps longer than this are marked 'drop' not 'fill'
        policy: 'skip', 'forward_fill', or 'mark_stale'

    Returns:
        list of dicts: [{date, action: "keep"/"fill"/"drop", gaps_days: int}]
    """
    result = []
    last_obs_date = None

    for trade_date in full_trading_calendar:
        if trade_date in dates_for_symbol:
            result.append({'date':trade_date, 'action':'keep','gap_days': 0})
            last_obs_date = trade_date
        else:
            if last_obs_date is None:
                #no data yet for this symbol
                result.append({'date':trade_date, 'action':'drop','gap_days': 0})
                continue

            gap = (trade_date - last_obs_date).days
            if gap > max_gap_days:
                result.append({'date':trade_date, 'action':'drop','gap_days': gap})
            elif policy == 'skip':
                result.append({'date':trade_date, 'action':'drop','gap_days': gap})
            else:
                #forward_fill or mark_stale
                result.append({'date':trade_date, 'action':'fill','gap_days': gap})
                
    return result



def drop_before_valid_from(df, valid_from: dict | None):
    """
    Drop option rows dated before a symbol's valid-from date.

    Needed when a ticker used to belong to a different security (e.g. "META" was
    the Roundhill Metaverse ETF until Facebook took the ticker on 2022-06-09).
    """
    if not valid_from or df.empty:
        return df
    dates = pd.to_datetime(df['date'])
    keep = pd.Series(True, index=df.index)
    for symbol, start in valid_from.items():
        keep &= ~((df['act_symbol'] == symbol) & (dates < pd.Timestamp(start)))
    n_drop = int((~keep).sum())
    if n_drop:
        logger.info("Dropped %d rows dated before their symbol's valid-from date", n_drop)
    return df[keep]


def pinned_iv_share_by_date(df, iv_floor: float = 0.02, min_bid: float = 0.05, min_time_value: float = 0.005):
    """
    Per date, the share of near-the-money quotes whose implied vol is unusable.

    The options source solved implied vol from a 'mark' price that is a 0.01
    placeholder for most symbols before mid-2010. On those dates an option that
    clearly has time value carries an implied vol at the solver's floor (~1.5%) and
    a delta of 0 or 1, and the other quotes of the day are just as wrong. A healthy
    date has almost no such rows, a broken one has about half, so the share
    separates the two cleanly.

    Only quotes with real time value are counted (mid price above intrinsic value by
    at least `min_time_value` of spot). An in-the-money option with no time value
    legitimately has an unsolvable implied vol, which is common on very calm days.

    Args:
        df: RAW (unfiltered) rows of one symbol with
            [date, call_put ('C'/'P'), strike, spot, moneyness, tau, bid, ask, iv, delta]

    Returns:
        Series indexed by date: among quotes with 0.95 <= K/S <= 1.05 and 10..120 days
        to expiry, the share that is pinned (iv < iv_floor or |delta| >= 0.98).
    """
    near = df[df['moneyness'].between(0.95, 1.05)
              & df['tau'].between(10 / 365, 120 / 365)
              & (df['bid'] >= min_bid)]
    sign = near['call_put'].map({'C': 1.0, 'P': -1.0}).astype('float64')
    intrinsic = (sign * (near['spot'] - near['strike'])).clip(lower=0.0)
    time_value = (near['bid'] + near['ask']) / 2.0 - intrinsic
    near = near[time_value >= min_time_value * near['spot']]
    pinned = (near['iv'] < iv_floor) | (near['delta'].abs() >= 0.98)
    return pinned.groupby(near['date']).mean()


def atm_moneyness_by_year(df, max_tau_days: int = 60):
    """
    Median strike/spot of roughly 50-delta, short-dated options per (symbol, year).

    A 50-delta option is at the money by definition, so this must be close to 1.0.
    It is the cheapest end-to-end check that 'spot' is the price the options were
    struck against. Run it BEFORE the moneyness filter.

    Returns DataFrame [act_symbol, year, n, atm_moneyness].
    """
    near = df[(df['delta'].abs() > 0.45) & (df['delta'].abs() < 0.55) & (df['tau'] <= max_tau_days / 365)]
    if near.empty:
        return pd.DataFrame(columns=['act_symbol', 'year', 'n', 'atm_moneyness'])
    year = pd.to_datetime(near['date']).dt.year.rename('year')
    out = near.groupby(['act_symbol', year])['moneyness'].agg(n='size', atm_moneyness='median')
    return out.reset_index()


def check_atm_moneyness(atm_table, low: float = 0.95, high: float = 1.08, min_n: int = 200):
    """
    Raise if any (symbol, year) has at-the-money options away from moneyness 1.

    Args:
        atm_table: output of atm_moneyness_by_year (may be several concatenated)
    """
    bad = atm_table[(atm_table['n'] >= min_n) &
                    ((atm_table['atm_moneyness'] < low) | (atm_table['atm_moneyness'] > high))]
    if len(bad):
        raise ValueError(
            "Spot price does not match the option strikes (50-delta options should sit at "
            f"moneyness ~1.0, allowed [{low}, {high}]):\n{bad.to_string(index=False)}\n"
            "Usual causes: a split- or dividend-adjusted price, or a ticker that changed hands."
        )
