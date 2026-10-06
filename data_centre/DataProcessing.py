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
import polars as pl
import numpy as np
import pandas as pd
from config import REQUIRED_COLUMNS
from typing import List


def _standardise_timestamp(df: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame | pl.DataFrame:
    return df.with_columns(pl.col('timestamp').cast(pl.Datetime('ms', time_zone='UTC')))


def _load_and_resample(filepath: str, freq: str) -> pd.DataFrame:
    df = pd.read_parquet(filepath)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")
    if 'mid_price' not in df.columns:
        df['mid_price'] = (df['bid_price'] + df['ask_price']) / 2
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df['expiration'] = pd.to_datetime(df['expiration'], utc=True)
    keep = ['symbol', 'timestamp', 'type', 'strike_price', 'expiration', 'underlying_price', 'mid_price']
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


def _svix_variance_for_slice(chain: pd.DataFrame, forward: float, tenor_years: float, r: float) -> float | None:
    if tenor_years <= 0 or chain.empty:
        return None
    otm = chain[((chain['type'] == 'put') & (chain['strike_price'] <= forward)) |
                ((chain['type'] == 'call') & (chain['strike_price'] >= forward))].copy()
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


def compute_svix(filepath: str, freq: str = '60min', maturities: List[float] = [1.0, 7.0, 30.0],
                 r: float = 0.0, vol_of_vol_window: int = 24) -> pd.DataFrame:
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

        var_cache = {}
        def var_for_expiry(expiry):
            if expiry not in var_cache:
                chain = snap[snap['expiration'] == expiry]
                tenor_years = chain['tenor_days'].iloc[0] / 360.0
                var = _svix_variance_for_slice(chain, forward, tenor_years, r)
                var_cache[expiry] = (tenor_years, var)
            return var_cache[expiry]

        row = []
        for target_days in target_days_list:
            below = [e for e in expiries if (e - ts).total_seconds() / 86400.0 <= target_days]
            above = [e for e in expiries if (e - ts).total_seconds() / 86400.0 > target_days]
            svix2 = None
            if below and above:
                T1, var1 = var_for_expiry(below[-1])
                T2, var2 = var_for_expiry(above[0])
                if var1 is not None and var2 is not None:
                    N1, N2, Nt = T1 * 360.0, T2 * 360.0, target_days
                    w = (N2 - Nt) / (N2 - N1)
                    total_var = w * (T1 * var1) + (1 - w) * (T2 * var2)
                    svix2 = total_var * (360.0 / target_days)
            elif expiries:
                nearest = min(expiries, key=lambda e: abs((e - ts).total_seconds() / 86400.0 - target_days))
                _, var = var_for_expiry(nearest)
                svix2 = var
            row.append(np.sqrt(svix2) if svix2 is not None and svix2 > 0 else np.nan)
        out_index.append(ts)
        out_rows.append(row)
    svix_df = pd.DataFrame(out_rows, index=pd.DatetimeIndex(out_index, name='timestamp'), columns=columns).sort_index()
    periods_per_year = pd.Timedelta(days=360) / pd.Timedelta(freq)
    log_changes = np.log(svix_df).diff()
    volvol = log_changes.rolling(window=vol_of_vol_window, min_periods=2).std() * np.sqrt(periods_per_year)
    volvol.columns = [f'{c}_vov' for c in columns]
    return pd.concat([svix_df, volvol], axis=1)


def _crash_state(scaled_drawdown: np.ndarray, kappa: float, hold: int) -> np.ndarray:
    """1 where the scaled drawdown breached -kappa at any of the last `hold` bars, NaN where undefined."""
    breach = pd.Series(np.where(np.isfinite(scaled_drawdown), scaled_drawdown <= -kappa, np.nan))
    state = breach.rolling(window=max(1, hold), min_periods=1).max()
    return np.where(np.isfinite(scaled_drawdown), state, np.nan)


def add_drawdown_dummy(df: pl.DataFrame | pl.LazyFrame, freq: str, crash_share: float = 0.05,
                       drawdown_window: int = 24, vol_window: int = 168, calibration_frac: float = 0.5,
                       hold: int | None = None) -> pl.DataFrame:
    """
    Crash STATE of an equal-weighted market index: a volatility-scaled trailing drawdown.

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
    drawdown_dummy.
    """
    if not 0.0 < crash_share < 1.0:
        raise ValueError(f"crash_share must be in (0, 1) (got {crash_share})")
    if not 0.0 < calibration_frac <= 1.0:
        raise ValueError(f"calibration_frac must be in (0, 1] (got {calibration_frac})")
    hold = max(1, drawdown_window // 4) if hold is None else int(hold)
    tmp = df.lazy().sort('timestamp')
    # Equal-weighted index: average the log returns across symbols at each timestamp, then sum over the bar.
    tmp = tmp.group_by('timestamp').agg(pl.col('log_returns').mean().alias('log_returns')).sort('timestamp')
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
         pl.Series('drawdown_dummy', state).fill_nan(None).cast(pl.Int8)])
    onsets = int(np.sum((state[1:] == 1) & (state[:-1] == 0)))
    print(f"[add_drawdown_dummy] kappa={kappa:.3f} set on the first {n_calibration} bars "
          f"(crash share there {np.nanmean(_crash_state(z_cal, kappa, hold)):.2%}); whole sample: crash share "
          f"{np.nanmean(state):.2%}, {onsets} crash episodes; window={drawdown_window} bars, "
          f"volatility over {vol_window} bars, hold={hold} bars")
    return tmp


class DataReader:

    def __init__(self, target_path: str, start_date: str, end_date: str, crash_share: float = 0.05,
                 freq: str = '1h', calibration_frac: float = 0.5, use_options: bool = False):
        """
        use_options: add the option-implied (SVIX) series to the network. Off by default: they are joined
        by exact timestamp, so every bar without an option value is dropped from the whole table, and
        they add three series per asset (the network then differs from one built without options).
        crash_share: share of bars in the crash state over the calibration period (see
        add_drawdown_dummy). Replaces the old `drawdown_threshold` (a fixed percentage fall).
        calibration_frac: first share of the sample on which the crash threshold is set; pass the
        training share so the labels of the validation and test blocks do not depend on their own data.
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
        self._spot_data = \
            pl.scan_parquet(
                source=[f'{target_path}/*/*/spot/{date.strftime(DATE_FORMAT)}' for date in self._date_range])
        self._spot_data = \
            self._spot_data.select(['timestamp', 'symbol', 'mid_price[0]']).rename({'symbol': 'underlying_name',
                                                                                    'mid_price[0]': 'underlying_price'})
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
        drawdown = add_drawdown_dummy(df=self._spot_data, freq=self._freq, crash_share=crash_share,
                                      drawdown_window=self._n_intraday_periods,
                                      vol_window=7 * self._n_intraday_periods,
                                      calibration_frac=calibration_frac)
        self.drawdown = drawdown.select(['timestamp', 'drawdown', 'drawdown_cutoff', 'scaled_drawdown',
                                         'realised_volatility', 'drawdown_dummy']).to_pandas()
        self.drawdown = self.drawdown.set_index('timestamp')
        self._resampled_vols_spots = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._resampled_vols_spots = self._resampled_vols_spots.drop_nulls('log_returns')
        self._resampled_vols_spots = \
            self._resampled_vols_spots.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left',
                                                        label='left', group_by='underlying_name')
        self._resampled_vols_spots = self._resampled_vols_spots.agg([(pl.col('log_returns') ** 2).sum().alias('rv'),
                                                                   (pl.col('log_returns') ** 4).sum().alias('vov')])
        self._resampled_vols_spots = self._resampled_vols_spots.with_columns(
            [(pl.col('rv') * self._annualised_scaling_factor).alias('rv'),
             (((2.0 / 3.0) * pl.col('vov')).sqrt() * self._annualised_scaling_factor).alias('vov')]
        )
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
            # self._spot_data = self._spot_data.sort(['underlying_name', 'timestamp'])
            self._perp_data = self._perp_data.with_columns(
                [pl.col('open_interest').log().diff().over('underlying_name').alias('open_interest_change'),
                 #pl.col('price').log().diff().over('underlying_name').alias('log_returns')
                ])
            self._perp_data = self._perp_data.sort(['underlying_name', 'timestamp'])
            self._perp_data = self._perp_data.drop_nulls(['open_interest_change']) #, 'log_returns'
            self._perp_data = \
                self._perp_data.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left',
                                                 label='left', group_by='underlying_name')
            self._perp_data = \
                self._perp_data.agg([(pl.col('open_interest_change') ** 2).sum().alias('open_interest_change_rv'),
                                     (pl.col('open_interest_change') ** 4).sum().alias('open_interest_change_vov'),
                                     #(pl.col('log_returns') ** 2).sum().alias('perps_rv'),
                                     #(pl.col('log_returns') ** 4).sum().alias('perps_vov'),
                                     (pl.col('perp_basis').mean()).alias('perp_basis')])
            self._perp_data = self._perp_data.with_columns(
                [(pl.col('open_interest_change_rv') * self._annualised_scaling_factor).alias('open_interest_change_rv'),
                 (((2.0 / 3.0) * pl.col('open_interest_change_vov')).sqrt() *
                  self._annualised_scaling_factor).alias('open_interest_change_vov')
                 #(pl.col('perps_rv') * self._annualised_scaling_factor).alias('perps_rv'),
                 #(((2.0 / 3.0) * pl.col('perps_vov')).sqrt() *
                  #self._annualised_scaling_factor).alias('perps_vov')
                 ]
            )
            self._perp_data = self._perp_data.sort(['underlying_name', 'timestamp'])
            # self._perp_data = self._perp_data.group_by_dynamic(index_column='timestamp', every='1m').agg(
            #     pl.col('open_interest_change').mean().alias('open_interest_change'))
            # self._perp_data = self._perp_data.with_columns(['underlying_name', 'timestamp', 'open_interest'])
            # self._perp_data = self._perp_data.sort(['timestamp'])
            # self._perp_data = \
            #     self._perp_data.group_by_dynamic(index_column='timestamp', every=self._freq,
            #                                      closed='left', label='left').agg(pl.col('open_interest').sum())
            # self._perp_data = self._perp_data.sort('timestamp')
        ###################################### Individual Option Features ##############################################
        self._svix = None
        option_chain_paths = \
            [path
             for date in self._date_range
             for path in Path(self._target_path).glob(f'*/*/options/{date.strftime(DATE_FORMAT)}')]
        self.n_option_files = len(option_chain_paths)
        if use_options and len(option_chain_paths) > 0:
            self._svix = dict()
            for underlying_name in SYMBOLS[:1]:
                symbol_option_chain_paths = \
                    [option_chain_path for option_chain_path in option_chain_paths if underlying_name
                     in option_chain_path.parts]
                symbol_svix = []
                for chain in symbol_option_chain_paths:
                    symbol_svix.append(compute_svix(filepath=chain, freq=self._freq))
                self._svix[underlying_name] = \
                    pl.from_dataframe(pd.concat(symbol_svix)).with_columns(
                        pl.lit(underlying_name).alias('underlying_name')).lazy()
            self._svix = pl.concat(self._svix.values())
            self._svix = _standardise_timestamp(self._svix)
            self._svix = self._svix.sort('timestamp').group_by('timestamp').agg(pl.col(pl.Float64).mean())
        ############################################## Whole Network ###################################################
        # FIX: this used to join self.drawdown into the feature table. After set_index('timestamp')
        # the pandas frame no longer has a 'timestamp' column (pl.from_dataframe drops the index),
        # so the join failed -- and the crash labels never belong in the feature table anyway.
        self._master_table = _standardise_timestamp(self._resampled_vols_spots)
        if self._svix is not None:
            self._master_table = self._master_table.join(self._svix, on='timestamp')
        if self._perp_data is not None:
            self._master_table = \
                self._master_table.join(_standardise_timestamp(self._perp_data),
                                        on=['underlying_name', 'timestamp'], how='left')
        self.network_table = None

    @property
    def uncertainty_type(self) -> str:
        return self._uncertainty_type

    @property
    def intraday_periods(self) -> int:
        return self._n_intraday_periods

    @uncertainty_type.setter
    def uncertainty_type(self, uncertainty_type: str) -> None:
        self._uncertainty_type = uncertainty_type
        common_cols = ['timestamp', 'underlying_name']
        if self._perp_data is not None:
            common_cols.append('perp_basis')
        if self._svix is not None:
            svix_cols = [f"svix_{d}{ {'rv': '', 'vov': '_vov'}[uncertainty_type]}" for d in ['1d', '7d', '30d']]
            common_cols = common_cols + svix_cols
        self.network_table = self._master_table.select(
            common_cols + [feature for feature in self._master_table.collect_schema().names()
                           if uncertainty_type in feature in feature and feature not in common_cols])

    @property
    def date_range(self):
        return self._date_range


if __name__ == '__main__':
    data_reader_obj = \
        DataReader(target_path='.', start_date='2023-01-01', end_date='2023-03-01', crash_share=.05)
    data_reader_obj.uncertainty_type = 'rv'
    print(data_reader_obj.network_table.collect().head())
    data_reader_obj.uncertainty_type = 'vov'
    print(data_reader_obj.network_table.collect().head())
    pdb.set_trace()