#from __future__ import annotations
import glob
from pathlib import Path
import os
import pdb
import pandas as pd
import polars as pl
import numpy as np
import re
from config import SYMBOLS, DATE_FORMAT

# Assets left out of the network and of the market index, whatever files the data directory holds
# (the files are found by pattern, not from config.SYMBOLS).
EXCLUDED_ASSETS = ('XRP',)


def _kept_assets():
    """Row filter: the asset name does not contain any excluded ticker (so 'XRP' and 'XRPUSDT' both go)."""
    name = pl.col('underlying_name').cast(pl.Utf8).str.to_uppercase()
    keep = pl.lit(True)
    for ticker in EXCLUDED_ASSETS:
        keep = keep & ~name.str.contains(ticker, literal=True)
    return keep


from config import REQUIRED_COLUMNS
from typing import List


def _standardise_timestamp(df: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame | pl.DataFrame:
    return df.with_columns(pl.col('timestamp').cast(pl.Datetime('ms', time_zone='UTC')))


# The three SVIX nodes: constant maturities in calendar days (1 day, 1 week, 1 month).
SVIX_MATURITIES = (1, 7, 30)
SVIX_COLUMNS = tuple(f'svix_{d}d' for d in SVIX_MATURITIES)
# Name under which the option-implied nodes enter the network: they describe the crypto market as a whole, so they
# appear ONCE in the graph instead of once per asset.
MARKET_NODE = 'CRYPTO'
# Quality checks of an option expiry before it enters the SVIX (see _svix_variance_for_slice). An expiry is dropped
# when more than SVIX_MAX_BAD_SHARE of its out-of-the-money quotes violate the no-arbitrage bounds (call price above
# the forward, put price above the strike), or when its approximate at-the-money implied volatility is outside
# SVIX_ATM_VOL_RANGE (annualised). Quotes outside the bounds are dropped in any case. SVIX_VERSION is part of the
# cache file names, so values cached before these checks are not reused.
SVIX_MAX_BAD_SHARE = 0.10
SVIX_ATM_VOL_RANGE = (0.05, 5.0)
SVIX_VERSION = 3
# From late August 2025 the BTC and ETH files also hold the USDC-settled (linear) options of Deribit, symbols such as
# BTC_USDC-1SEP25-108000-P. Their prices are already in USD but were stored multiplied by the underlying price, like
# the coin-settled options converted from coin to USD (e.g. 49,330,610 = 455.00 USD x 108,418.92). A linear family of
# one file is put back in USD when at least LINEAR_UNIT_SHARE of its quotes exceed the no-arbitrage bound
# max(underlying, strike), which no correctly priced option does (see _fix_linear_option_units).
LINEAR_UNIT_SHARE = 0.05
# The perpetuals files start on 4 January 2024, and open interest builds up from almost zero over the first day and a
# half (hourly changes of several hundred percent, data start-up rather than trading). The first PERP_BURN_IN_HOURS of
# every perpetual are left out (open-interest change and basis alike).
PERP_BURN_IN_HOURS = 48


def _fix_linear_option_units(df: pd.DataFrame) -> pd.DataFrame:
    """
    Puts back in USD the linear (USDC-settled) option families of one option file whose prices were stored multiplied
    by the underlying price. A family is the symbol prefix before the first '-' (e.g. 'BTC_USDC'); only prefixes with
    an underscore (linear options) are considered, and a family is rescaled -- every price column divided by the row's
    underlying price -- when at least LINEAR_UNIT_SHARE of its quotes are above max(underlying price, strike).
    """
    if df.empty or 'symbol' not in df or 'mid_price' not in df:
        return df
    family = df['symbol'].astype(str).str.split('-').str[0]
    linear = family.str.contains('_', regex=False)
    if not linear.any():
        return df
    bound = np.maximum(df['underlying_price'].astype(float), df['strike_price'].astype(float))
    above = (df['mid_price'].astype(float) > bound) & linear
    share = above.groupby(family).mean()
    wrong = family.isin(share[share >= LINEAR_UNIT_SHARE].index) & linear
    if wrong.any():
        df = df.copy()
        scale = df.loc[wrong, 'underlying_price'].astype(float)
        for column in ('bid_price', 'ask_price', 'mid_price', 'last_price', 'mark_price'):
            if column in df:
                df.loc[wrong, column] = df.loc[wrong, column].astype(float) / scale
    return df
OPTION_COLUMNS = ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'bid_price',
                  'ask_price', 'mid_price', 'underlying_name']


def _load_and_resample(filepath: str, freq: str) -> pd.DataFrame:
    import pyarrow.parquet as pq
    available = set(pq.read_schema(filepath).names)
    df = pd.read_parquet(filepath, columns=[c for c in OPTION_COLUMNS if c in available])
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")
    if 'mid_price' not in df.columns:
        df['mid_price'] = (df['bid_price'] + df['ask_price']) / 2
    df = _fix_linear_option_units(df)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df['expiration'] = pd.to_datetime(df['expiration'], utc=True)
    keep =['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'mid_price']
    df = df[keep].set_index('timestamp').sort_index()
    # pd.to_timedelta: as a pandas OFFSET string '5m' means five MONTHS (minutes are 'min'), whereas polars --
    # which the rest of DataReader uses -- reads '5m' as five minutes. A Timedelta is unambiguous.
    resampled = df.groupby('symbol', group_keys=True).resample(pd.to_timedelta(freq)).last()
    if 'symbol' in resampled.columns:
        resampled = resampled.drop(columns='symbol')
    resampled = resampled.groupby(level='symbol').ffill()
    resampled = resampled.dropna(subset=['mid_price', 'underlying_price', 'strike_price', 'expiration'])
    resampled = resampled.reset_index()
    return resampled


def _atm_vol(chain: pd.DataFrame, forward: float, tenor_years: float) -> float:
    """Approximate at-the-money implied volatility of an expiry (Brenner and Subrahmanyam, 1988: price ~ 0.4 F sigma
    sqrt(T)), from the mean mid price at the strike closest to the forward; NaN when it cannot be computed."""
    if chain.empty or tenor_years <= 0 or not np.isfinite(forward) or forward <= 0:
        return float('nan')
    strike = chain['strike_price'].iloc[int(np.argmin(np.abs(chain['strike_price'].to_numpy() - forward)))]
    price = chain.loc[chain['strike_price'] == strike, 'mid_price'].mean()
    return float(price / (0.3989 * forward * np.sqrt(tenor_years)))


def _svix_variance_for_slice(chain: pd.DataFrame, forward: float, tenor_years: float, r: float,
                             max_bad_share: float = SVIX_MAX_BAD_SHARE,
                             atm_vol_range: tuple = SVIX_ATM_VOL_RANGE) -> float | None:
    """
    SVIX variance of one expiry, 2 e^{rT} / (T F^2) * integral of out-of-the-money option prices over strikes, or None
    when the expiry fails the quality checks:
      * quotes above the no-arbitrage bounds (call > F, put > K) are dropped; if they are more than `max_bad_share`
        of the out-of-the-money quotes, the expiry as a whole is dropped (its prices are not in the units the formula
        assumes, or not usable);
      * the approximate at-the-money implied volatility must lie in `atm_vol_range` (annualised);
      * at least three strikes must remain.
    """
    if tenor_years <= 0 or chain.empty or not np.isfinite(forward) or forward <= 0:
        return None
    otm = chain[((chain['type'] == 'put') & (chain['strike_price'] <= forward)) |
                ((chain['type'] == 'call') & (chain['strike_price'] >= forward))].copy()
    if otm.empty:
        return None
    bound = np.where(otm['type'] == 'call', forward, otm['strike_price'])
    bad = (otm['mid_price'].to_numpy() > bound) | ~(otm['mid_price'].to_numpy() >= 0)
    if bad.mean() > max_bad_share:
        return None
    lo, hi = atm_vol_range
    atm = _atm_vol(chain[chain['mid_price'] >= 0], forward, tenor_years)
    if np.isfinite(atm) and not (lo <= atm <= hi):
        return None
    otm = otm[~bad]
    otm = otm.groupby('strike_price', as_index=False)['mid_price'].mean()
    otm = otm.sort_values('strike_price')
    if len(otm) < 3:
        return None
    strikes = otm['strike_price'].to_numpy()
    prices = otm['mid_price'].to_numpy()
    dK = np.empty_like(strikes)
    dK[0] = strikes[1] - strikes[0]
    dK[-1] = strikes[-1] - strikes[-2]
    dK[1:-1] = (strikes[2:] - strikes[:-2]) / 2
    integral = np.sum(dK * prices)
    variance = (2 * np.exp(r * tenor_years) / (tenor_years * forward ** 2)) * integral
    return float(variance)


def compute_svix(filepath: str, freq: str = '60min', maturities: List[float] = SVIX_MATURITIES,
                 r: float = 0.0) -> pd.DataFrame:
    """
    SVIX (Martin, 2017) of one daily option-chain file at every bar of `freq`: for each expiry, the variance
    2 e^{rT} / (T F^2) * integral of out-of-the-money put and call prices over strikes, then the total variance
    interpolated linearly in time between the two expiries that bracket each target maturity (`maturities`, in
    calendar days), annualised on a 360-day year and returned as a volatility. Columns svix_<d>d.
    Quotes are the last known quote of each contract in the bar (the files record updates, so a missing value
    means "no new quote" and the previous one is carried forward within the day).
    """
    data = _load_and_resample(filepath, freq)
    target_days_list = [float(m) for m in maturities]
    columns = [f"svix_{int(d)}d" for d in target_days_list]
    out_index, out_rows = [], []
    for ts, snap in data.groupby('timestamp'):
        forward = snap['underlying_price'].mean()
        if not np.isfinite(forward) or forward <= 0:
            continue
        tenors_days = (snap['expiration'] - ts).dt.total_seconds() / 86400.0
        snap = snap.assign(tenor_days=tenors_days)
        snap = snap[snap['tenor_days'] > 0]
        if snap.empty:
            continue
        expiries = sorted(snap['expiration'].unique())

        # each expiry with its own forward (median underlying price of its quotes); the expiries that fail the
        # quality checks of _svix_variance_for_slice are left out of the interpolation
        valid = {}
        for expiry in expiries:
            chain = snap[snap['expiration'] == expiry]
            tenor_years = chain['tenor_days'].iloc[0] / 360.0
            expiry_forward = float(chain['underlying_price'].median())
            var = _svix_variance_for_slice(chain, expiry_forward, tenor_years, r)
            if var is not None and np.isfinite(var) and var > 0:
                valid[expiry] = (tenor_years, var)
        days = {e: (e - ts).total_seconds() / 86400.0 for e in valid}

        row = []
        for target_days in target_days_list:
            below = [e for e in valid if days[e] <= target_days]
            above = [e for e in valid if days[e] > target_days]
            svix2 = None
            if below and above:
                T1, var1 = valid[max(below, key=days.get)]
                T2, var2 = valid[min(above, key=days.get)]
                N1, N2, Nt = T1 * 360.0, T2 * 360.0, target_days
                w = (N2 - Nt) / (N2 - N1)
                total_var = w * (T1 * var1) + (1 - w) * (T2 * var2)
                svix2 = total_var * (360.0 / target_days)
            elif valid:
                nearest = min(valid, key=lambda e: abs(days[e] - target_days))
                svix2 = valid[nearest][1]
            row.append(np.sqrt(svix2) if svix2 is not None and svix2 > 0 else np.nan)
        out_index.append(ts)
        out_rows.append(row)
    return pd.DataFrame(out_rows, index=pd.DatetimeIndex(out_index, name='timestamp'), columns=columns).sort_index()


def _svix_for_file(path, freq: str, cache_dir: str | None) -> pd.DataFrame:
    """compute_svix of one file, read from / saved to `cache_dir` (one parquet file per option file and bar size)."""
    cached = None
    if cache_dir:
        parts = Path(path).parts
        cached = Path(cache_dir) / f"{'_'.join(parts[-4:-2])}_{parts[-1]}_{freq}_v{SVIX_VERSION}.parquet"
        if cached.exists():
            return pd.read_parquet(cached)
    try:
        out = compute_svix(filepath=str(path), freq=freq)
    except Exception as exc:                  # an unreadable or incomplete chain: that day has no SVIX, the run goes on
        print(f"[svix] WARNING: {path} skipped ({type(exc).__name__}: {exc})")
        return None
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cached)
    return out


def svix_series(option_paths: list, freq: str, underlyings=None, cache_dir: str | None = None,
                n_jobs: int = 1, max_fill_bars: int | None = None) -> pd.DataFrame | None:
    """
    The crypto-market SVIX at each maturity (svix_1d, svix_7d, svix_30d), one value per bar (UTC):
      * the daily option chains under <target>/<asset>/<year>/options/ are turned into one SVIX series per
        underlying with compute_svix (in parallel, cached per file). `underlyings`: tickers matched on the asset
        folder name ('BTC' matches 'BTCUSDT'); None (default) = every asset with option chains, except
        EXCLUDED_ASSETS;
      * each underlying's series is carried forward over gaps of at most `max_fill_bars` bars (default: one hour) --
        no quotes yet at the start of a day, a short interruption -- and stays missing over longer gaps (a day
        without a chain);
      * at every bar, each maturity is the EQUALLY WEIGHTED average of the SVIX of the underlyings available at that
        bar: 1/n each, n = the number of underlyings with a value. An underlying without a chain on a date simply
        does not enter that date's average; there is no other weighting and no adjustment for the missing ones.
    Returns None when no usable option chain is found.
    """
    def asset_of(p):
        return Path(p).parts[-4]
    excluded = tuple(t.upper() for t in EXCLUDED_ASSETS)
    candidates = [p for p in option_paths if not any(t in asset_of(p).upper() for t in excluded)]
    if underlyings:
        tickers = [str(u).upper() for u in underlyings]
        candidates = [p for p in candidates if any(t in asset_of(p).upper() for t in tickers)]
    else:
        tickers = sorted({asset_of(p).upper() for p in candidates})
    if not candidates:
        return None
    if n_jobs and n_jobs > 1:
        from joblib import Parallel, delayed
        frames = Parallel(n_jobs=n_jobs)(delayed(_svix_for_file)(p, freq, cache_dir) for p in candidates)
    else:
        frames = [_svix_for_file(p, freq, cache_dir) for p in candidates]
    by_asset = {}
    for p, f in zip(candidates, frames):
        if f is not None and len(f):
            by_asset.setdefault(asset_of(p), []).append(f)
    for ticker in tickers:
        if not any(ticker in name.upper() for name in by_asset):
            print(f"[svix] WARNING: no usable option chain for {ticker}")
    if not by_asset:
        return None
    step = pd.to_timedelta(freq)
    limit = max_fill_bars if max_fill_bars is not None else max(1, int(pd.Timedelta('1h') / step))
    per_asset = {}
    for asset, fs in sorted(by_asset.items()):
        one = pd.concat(fs)
        one.index = pd.DatetimeIndex(one.index)
        one.index = one.index.tz_localize('UTC') if one.index.tz is None else one.index.tz_convert('UTC')
        per_asset[asset] = one.groupby(level=0).mean().sort_index()
    start = min(v.index[0] for v in per_asset.values())
    end = max(v.index[-1] for v in per_asset.values())
    grid = pd.date_range(start, end, freq=step, name='timestamp')
    for asset, one in per_asset.items():
        one = one.reindex(grid)
        per_asset[asset] = one.ffill(limit=limit) if limit > 0 else one
    columns = [c for c in SVIX_COLUMNS if any(c in v.columns for v in per_asset.values())]
    # one column per underlying for each maturity, then the equal-weighted mean over those with a value
    svix = pd.DataFrame({c: pd.concat([v[c] for v in per_asset.values() if c in v.columns], axis=1).mean(axis=1)
                         for c in columns}, index=grid)
    n_available = pd.concat([v[columns].notna().all(axis=1) for v in per_asset.values()], axis=1).sum(axis=1)
    counts = n_available[svix.notna().any(axis=1)].value_counts().sort_index(ascending=False)
    print(f"[svix] equal-weighted SVIX of {len(per_asset)} underlying(s) ({', '.join(per_asset)}); bars by number "
          f"averaged: " + ', '.join(f"{int(k)}: {v / counts.sum():.1%}" for k, v in counts.items()))
    return svix


def _after_perp_burn_in(frame, hours: float = PERP_BURN_IN_HOURS):
    """Perpetuals rows from PERP_BURN_IN_HOURS after each perpetual's first row (with positive open interest)."""
    if not hours:
        return frame
    return frame.filter(pl.col('timestamp') >= pl.col('timestamp').min().over('underlying_name')
                        + pl.duration(milliseconds=int(hours * 3600 * 1000)))


def _crash_state(scaled_drawdown: np.ndarray, kappa: float, hold: int) -> np.ndarray:
    """1 where the scaled drawdown breached -kappa at any of the last `hold` bars, NaN where undefined."""
    breach = pd.Series(np.where(np.isfinite(scaled_drawdown), scaled_drawdown <= -kappa, np.nan))
    state = breach.rolling(window=max(1, hold), min_periods=1).max()
    return np.where(np.isfinite(scaled_drawdown), state, np.nan)


CRASH_INDICES = ('equal', 'btc', 'weighted')


def _index_returns(tmp: pl.LazyFrame, index: str, weights: dict | None) -> pl.LazyFrame:
    """
    Market index return at each timestamp from the per-asset log returns:
      'equal'    equal-weighted average over the assets observed at that timestamp (the original definition)
      'btc'      Bitcoin alone
      'weighted' fixed weights {ticker: weight} (e.g. approximate market capitalisations), renormalised over the
                 assets observed at that timestamp; an asset matches a ticker when its name contains it
    """
    if index not in CRASH_INDICES:
        raise ValueError(f"crash index must be one of {CRASH_INDICES} (got {index!r})")
    name = pl.col('underlying_name').cast(pl.Utf8).str.to_uppercase()
    if index == 'btc':
        return tmp.filter(name.str.contains('BTC', literal=True)).group_by('timestamp').agg(
            pl.col('log_returns').mean().alias('log_returns'))
    if index == 'weighted':
        if not weights:
            raise ValueError("the 'weighted' crash index needs weights, e.g. {'BTC': 0.6, 'ETH': 0.25, ...}")
        w = pl.lit(None, dtype=pl.Float64)
        for ticker, value in weights.items():
            w = pl.when(name.str.contains(str(ticker).upper(), literal=True)).then(pl.lit(float(value))).otherwise(w)
        tmp = tmp.with_columns(w.alias('_w')).filter(pl.col('_w').is_not_null() & pl.col('log_returns').is_not_null())
        return tmp.group_by('timestamp').agg(
            ((pl.col('log_returns') * pl.col('_w')).sum() / pl.col('_w').sum()).alias('log_returns'))
    return tmp.group_by('timestamp').agg(pl.col('log_returns').mean().alias('log_returns'))


def add_drawdown_dummy(df: pl.DataFrame | pl.LazyFrame, freq: str, crash_share: float = 0.05,
                       drawdown_window: int = 24, vol_window: int = 168, calibration_frac: float = 0.5,
                       hold: int | None = None, index: str = 'equal', weights: dict | None = None) -> pl.DataFrame:
    """
    Crash STATE of a market index: a volatility-scaled trailing drawdown. `index` / `weights` choose the index
    (equal-weighted by default; see _index_returns).

    Everything stamped at bar s describes the market AT TIME s and uses only returns before s --
    the same convention as the network features (a snapshot at s uses data strictly before s).
    So the flag at s is observable at s, and "the flag one bar after the last input" is a
    genuine one-step-ahead label.

        P_s    index level at time s (cumulated equal-weighted log returns of bars before s)
        DD_s   = P_s / max(P_{s-W}, ..., P_s) - 1                    trailing drawdown, W = drawdown_window
        sigma_s  std of bar returns over the `vol_window` bars that end where the drawdown
                 window starts (so the drop itself does not inflate its own yardstick)
        z_s    = DD_s / (sigma_s * sqrt(W))                          scaled drawdown
        breach_s = z_s <= -kappa
        drawdown_dummy_s = 1 if a breach occurred at any of the last `hold` bars (default W // 4),
                 so a drawdown hovering around the threshold stays one episode instead of
                 producing a string of spurious onsets. This is causal: it never looks ahead.
                 A longer hold merges more but leaves fewer, longer episodes.

    kappa is set ONCE, on the first `calibration_frac` of the bars (the training period), so
    that `crash_share` of those bars are in the crash state, and is then applied unchanged to
    the rest of the sample: validation / test labels do not depend on their own data.

    The first vol_window + W bars have no volatility estimate; their flag is null.

    Replaces the previous forward-looking flag ("a >= threshold fall occurs within the next day"),
    which was not observable at s and made the label horizon one day instead of one bar.
    cf. the CMAX crisis indicator of Patel and Sarkar (1998) and drawdown-based crash
    definitions (Johansen and Sornette, 2001).

    Returns one row per bar: timestamp, market_returns, price, drawdown, volatility,
    scaled_drawdown, drawdown_cutoff (the drawdown level that triggers a breach at that bar),
    drawdown_dummy, kappa (the calibrated threshold, the same on every row).
    """
    if not 0.0 < crash_share < 1.0:
        raise ValueError(f"crash_share must be in (0, 1) (got {crash_share})")
    if not 0.0 < calibration_frac <= 1.0:
        raise ValueError(f"calibration_frac must be in (0, 1] (got {calibration_frac})")
    hold = max(1, drawdown_window // 4) if hold is None else int(hold)
    tmp = df.lazy().sort('timestamp')
    # Index return at each timestamp (equal-weighted average across symbols by default), then summed over the bar.
    tmp = _index_returns(tmp, index, weights).sort('timestamp')
    tmp = tmp.group_by_dynamic(
        index_column='timestamp', every=freq).agg(pl.col('log_returns').sum().alias('market_returns'))
    # market_returns at s is the return of bar [s, s + freq). Shift by one so that price at s is the
    # level at the OPEN of bar s, i.e. it contains no information from s onwards.
    tmp = tmp.with_columns(pl.col('market_returns').cum_sum().shift(1).fill_null(0.0).exp().alias('price'))
    tmp = tmp.with_columns(
        [(pl.col('price') / pl.col('price').rolling_max(window_size=drawdown_window + 1) - 1.0).alias('drawdown'),
         pl.col('market_returns').rolling_std(window_size=vol_window).shift(drawdown_window + 1)
         .alias('volatility'),
         # realised volatility of the index over the `drawdown_window` bars that END at s (bars before s only):
         # the plain "how turbulent is the market right now" measure, used as a competitor of the network statistics
         pl.col('market_returns').rolling_std(window_size=drawdown_window).shift(1).alias('realised_volatility')])
    tmp = tmp.with_columns(
        (pl.col('drawdown') / (pl.col('volatility') * float(np.sqrt(drawdown_window)))).alias('scaled_drawdown'))
    tmp = tmp.collect()

    z = tmp['scaled_drawdown'].to_numpy().astype(float)
    z = np.where(np.isfinite(z), z, np.nan)
    n_calibration = int(len(z) * calibration_frac)
    z_cal = z[:n_calibration]
    if np.isfinite(z_cal).sum() < 10 * hold:
        raise ValueError(f"Only {int(np.isfinite(z_cal).sum())} usable bars in the calibration period "
                         f"({n_calibration} bars, of which the first {vol_window + drawdown_window} have no "
                         f"volatility estimate) -- too few to set the crash threshold. Use a longer sample.")
    # Largest kappa (strictest threshold) for which at least `crash_share` of calibration bars are in the
    # crash state. The share is monotone in kappa, so bisect.
    lo, hi = 0.0, float(-np.nanmin(z_cal)) + 1e-9
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.nanmean(_crash_state(z_cal, mid, hold)) >= crash_share:
            lo = mid
        else:
            hi = mid
    kappa = lo
    state = _crash_state(z, kappa, hold)
    tmp = tmp.with_columns(
        [(-kappa * pl.col('volatility') * float(np.sqrt(drawdown_window))).alias('drawdown_cutoff'),
         pl.Series('drawdown_dummy', state).fill_nan(None).cast(pl.Int8),
         pl.lit(float(kappa)).alias('kappa')])
    onsets = int(np.sum((state[1:] == 1) & (state[:-1] == 0)))
    print(f"[add_drawdown_dummy] kappa={kappa:.3f} set on the first {n_calibration} bars "
          f"(crash share there {np.nanmean(_crash_state(z_cal, kappa, hold)):.2%}); whole sample: crash share "
          f"{np.nanmean(state):.2%}, {onsets} crash episodes; window={drawdown_window} bars, "
          f"volatility over {vol_window} bars, hold={hold} bars, {index} index")
    return tmp


class DataReader:

    def __init__(self, target_path: str, start_date: str, end_date: str, crash_share: float = 0.05,
                 freq: str = '1h', calibration_frac: float = 0.5, use_options: bool = False,
                 crash_index: str = 'equal', crash_index_weights: dict | None = None,
                 crash_hold_hours: float | None = None, svix_underlyings=None, svix_cache_dir: str | None = None,
                 n_jobs: int = 1):
        """
        The network table has one row per (asset, bar) with the asset's realised variance (rv, spot) and, when
        perpetuals files exist, the signed log change in open interest and the basis.
        use_options: also add the three SVIX nodes (1 day, 1 week, 1 month; see svix_series): at every bar, the
        equally weighted average of the SVIX of the underlyings whose option chains are available at that bar
        (`svix_underlyings`: None = every asset with option chains). They describe the market as a
        whole, so they enter the table ONCE, as rows of the pseudo-asset MARKET_NODE, not once per asset; a bar
        without options only leaves these three nodes missing. svix_cache_dir: where the SVIX of each option file
        is cached (recommended: the chains are large); n_jobs: processes for the SVIX computation.
        crash_share: share of bars in the crash state over the calibration period (see
        add_drawdown_dummy). Replaces the old `drawdown_threshold` (a fixed percentage fall).
        calibration_frac: first share of the sample on which the crash threshold is set; pass the
        training share so the labels of the validation and test blocks do not depend on their own data.
        crash_index / crash_index_weights: the market index the crash state is defined on ('equal' = equal-weighted
        average of the assets, 'btc' = Bitcoin only, 'weighted' = fixed weights {ticker: weight}).
        crash_hold_hours: how long the crash state stays on after the last breach (None = a quarter of the drawdown
        window, i.e. 6 hours for a one-day window).
        """
        self._target_path = target_path
        self._date_range = pd.date_range(start=start_date, end=end_date, inclusive='left')
        self._start_date = start_date
        self._end_date = end_date
        self._underlying_name = None
        self._freq = freq
        self._n_intraday_periods = pd.to_timedelta('1D') // pd.to_timedelta(self._freq)
        self._annualised_scaling_factor = pd.to_timedelta('360D') // pd.to_timedelta(self._freq)
        ######################################## Aggregated Spot Features ##############################################
        # The spot files do not all store the same column types (mid_price[0] is Float32 on some days and
        # Float64 on others), which makes a single scan over all files panic. As for the perpetuals, each
        # file is scanned on its own, reduced to the columns used below, cast to one schema and only then
        # stacked.
        spot_paths = [path
                      for date in self._date_range
                      for path in Path(self._target_path).glob(f'*/*/spot/{date.strftime(DATE_FORMAT)}')]
        if len(spot_paths) == 0:
            raise FileNotFoundError(f"No spot files found under {self._target_path} between {start_date} "
                                    f"and {end_date}")
        self._spot_data = pl.concat(
            [_standardise_timestamp(pl.scan_parquet(path).select(
                [pl.col('timestamp'),
                 pl.col('symbol').cast(pl.Utf8).alias('underlying_name'),
                 pl.col('mid_price[0]').cast(pl.Float64, strict=False).alias('underlying_price')]))
             for path in spot_paths], how='vertical_relaxed')
        self._spot_data = self._spot_data.filter(_kept_assets())
        self._spot_data = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._spot_data = self._spot_data.with_columns(
            pl.col('underlying_price').log().diff().over('underlying_name').alias('log_returns'))
        self._spot_data = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._spot_data = self._spot_data.group_by_dynamic(index_column='timestamp', every='1m',
                                                           group_by='underlying_name').agg(
                pl.col('log_returns').sum().alias('log_returns'))
        # Crash state at each bar: drawdown from the trailing one-day peak, scaled by the volatility of
        # the preceding week, flagged when it breaches a threshold fixed on the calibration period.
        # Backward-looking, so the flag at bar s is observable at s.
        hold = None if crash_hold_hours is None else \
            max(1, int(round(crash_hold_hours * self._n_intraday_periods / 24)))
        drawdown = add_drawdown_dummy(df=self._spot_data, freq=self._freq, crash_share=crash_share,
                                      drawdown_window=self._n_intraday_periods,
                                      vol_window=7 * self._n_intraday_periods,
                                      calibration_frac=calibration_frac, hold=hold,
                                      index=crash_index, weights=crash_index_weights)
        # market_returns at s is the index return over the bar [s, s + freq): an OUTCOME at s, kept for the economic
        # evaluation only (never a predictor)
        self.drawdown = drawdown.select(['timestamp', 'drawdown', 'drawdown_cutoff', 'scaled_drawdown',
                                         'realised_volatility', 'drawdown_dummy', 'market_returns']).to_pandas()
        self.drawdown = self.drawdown.set_index('timestamp')
        # the calibrated threshold: a bar is in the crash state when its scaled drawdown is <= -kappa
        self.kappa = float(drawdown['kappa'][0])
        self._resampled_vols_spots = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._resampled_vols_spots = self._resampled_vols_spots.drop_nulls('log_returns')
        self._resampled_vols_spots = \
            self._resampled_vols_spots.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left',
                                                        label='left', group_by='underlying_name')
        self._resampled_vols_spots = self._resampled_vols_spots.agg((pl.col('log_returns') ** 2).sum().alias('rv'))
        self._resampled_vols_spots = self._resampled_vols_spots.with_columns(
            (pl.col('rv') * self._annualised_scaling_factor).alias('rv'))
        self._resampled_vols_spots = self._resampled_vols_spots.sort(['underlying_name', 'timestamp'])
        ####################################### Aggregated Perps Features ##############################################
        perp_paths = [path
                      for date in self._date_range
                      for path in Path(self._target_path).glob(f'*/*/perpetuals/{date.strftime(DATE_FORMAT)}')]
        if len(perp_paths) == 0:
            self._perp_data = None
        else:
            # The perpetuals files do not all store the same column types (open_interest is text in some
            # days and a float in others), which makes a single scan over all files fail. Each file is
            # therefore scanned on its own, reduced to the columns used below, cast to one schema
            # (unparseable values become null) and only then stacked.
            self._perp_data = pl.concat(
                [pl.scan_parquet(path).select(
                    ['timestamp', 'underlying_name'] +
                    [pl.col(name).cast(pl.Float64, strict=False)
                     for name in ('underlying_price', 'price', 'open_interest')])
                 for path in perp_paths], how='vertical_relaxed')
            self._perp_data = self._perp_data.filter(_kept_assets())
            self._perp_data = \
                self._perp_data.with_columns((pl.col('underlying_price').sub(pl.col('price'))).alias('perp_basis'))
            self._perp_data = \
                self._perp_data.with_columns(pl.col('perp_basis')/(pl.col('underlying_price')).alias('perp_basis'))
            self._perp_data = self._perp_data.sort(['underlying_name', 'timestamp'])
            self._perp_data = self._perp_data.filter(pl.col('open_interest') > 0)
            self._perp_data = _after_perp_burn_in(self._perp_data)
            self._perp_data = \
                self._perp_data.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left',
                                                 label='left', group_by='underlying_name')
            self._perp_data = self._perp_data.agg([pl.col('open_interest').last().alias('open_interest'),
                                                   pl.col('perp_basis').mean().alias('perp_basis')])
            self._perp_data = self._perp_data.sort(['underlying_name', 'timestamp'])
            consecutive = (pl.col('timestamp').diff().over('underlying_name')
                           == pl.duration(milliseconds=int(pd.to_timedelta(self._freq).total_seconds() * 1000)))
            self._perp_data = self._perp_data.with_columns(
                pl.when(consecutive).then(pl.col('open_interest').log().diff().over('underlying_name'))
                .otherwise(None).alias('open_interest_change'))
            self._perp_data = self._perp_data.select(['timestamp', 'underlying_name', 'open_interest_change',
                                                      'perp_basis'])
        ######################################## Option-Implied Features ###############################################
        self._svix = None
        option_chain_paths = \
            [path
             for date in self._date_range
             for path in Path(self._target_path).glob(f'*/*/options/{date.strftime(DATE_FORMAT)}')]
        self.n_option_files = len(option_chain_paths)
        if use_options and len(option_chain_paths) > 0:
            svix = svix_series(option_chain_paths, freq=self._freq, underlyings=svix_underlyings,
                               cache_dir=svix_cache_dir, n_jobs=n_jobs)
            if svix is not None:
                self._svix = _standardise_timestamp(pl.from_pandas(svix.reset_index()).with_columns(
                    pl.lit(MARKET_NODE).alias('underlying_name')).lazy())
                print(f"[DataReader] SVIX nodes {', '.join(SVIX_COLUMNS)} from {self.n_option_files} option files "
                      f"({'all underlyings with chains' if not svix_underlyings else ', '.join(map(str, svix_underlyings))}"
                      f"); {float(svix.notna().all(axis=1).mean()):.1%} of {len(svix)} bars have all three")
        ############################################## Whole Network ###################################################
        self._master_table = _standardise_timestamp(self._resampled_vols_spots)
        if self._perp_data is not None:
            self._master_table = \
                self._master_table.join(_standardise_timestamp(self._perp_data),
                                        on=['underlying_name', 'timestamp'], how='left')
        if self._svix is not None:
            # the market-level nodes are extra rows (pseudo-asset MARKET_NODE); their other features are empty, as
            # the SVIX columns are for the assets, and the empty (asset, feature) pairs are dropped when the table is
            # made wide
            self._master_table = pl.concat([self._master_table, self._svix], how='diagonal_relaxed')
        feature_cols = ['rv'] + (['open_interest_change', 'perp_basis'] if self._perp_data is not None else []) + \
            (list(SVIX_COLUMNS) if self._svix is not None else [])
        names = self._master_table.collect_schema().names()
        self.network_table = self._master_table.select(['timestamp', 'underlying_name'] +
                                                       [c for c in feature_cols if c in names])

    @property
    def intraday_periods(self) -> int:
        return self._n_intraday_periods

    @property
    def date_range(self):
        return self._date_range


if __name__ == '__main__':
    data_reader_obj = \
        DataReader(target_path='.', start_date='2023-01-01', end_date='2023-03-01', crash_share=.05)
    print(data_reader_obj.network_table.collect().head())