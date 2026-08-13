import os
import pdb
import pandas as pd
import polars as pl
import numpy as np
from config import SYMBOLS, DATE_FORMAT


import polars as pl


def add_drawdown_dummy(df: pl.DataFrame, freq: str, threshold: float = 0.20) -> pl.DataFrame:
    tmp = df.sort('timestamp')
    tmp = \
        tmp.group_by_dynamic(index_column='timestamp', every=freq).agg(pl.col('log_returns').mean()
                                                                       .alias('market_returns'))
    tmp = tmp.with_columns(pl.col('market_returns').cum_sum().exp().alias('wealth_index'))
    tmp = tmp.with_columns(pl.col('wealth_index').cum_max().shift(1).alias('historical_peak'))
    tmp = tmp.with_columns((pl.col('wealth_index') / pl.col('historical_peak') - 1.0).alias('drawdown'))
    tmp = tmp.with_columns((pl.col('drawdown') <= -threshold).cast(pl.Int8).alias('drawdown_dummy'))
    return tmp


class DataReader:

    def __init__(self, target_path: str, start_date: str, end_date: str, drawdown_threshold: float, freq: str = '1h'):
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
        self._spot_data = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._spot_data = self._spot_data.with_columns(
            pl.col('underlying_price').log().diff().over('underlying_name').alias('log_returns'))
        self._spot_data = self._spot_data.sort(['underlying_name', 'timestamp'])
        self._spot_data = self._spot_data.group_by_dynamic(index_column='timestamp', every='1m',
                                                           group_by='underlying_name').agg(
                pl.col('log_returns').sum().alias('log_returns'))
        drawdown = add_drawdown_dummy(df=self._spot_data, freq=self._freq, threshold=drawdown_threshold)
        self.drawdown = drawdown.select(['timestamp', 'drawdown_dummy']).collect().to_pandas().set_index('timestamp')
        resampled_vols_spots = self._spot_data.sort(['underlying_name', 'timestamp'])
        resampled_vols_spots = resampled_vols_spots.drop_nulls('log_returns')
        resampled_vols_spots = \
            resampled_vols_spots.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left',
                                                  label='left', group_by='underlying_name')
        resampled_vols_spots = resampled_vols_spots.agg([(pl.col('log_returns') ** 2).sum().alias('rv'),
                                                         (pl.col('log_returns') ** 4).sum().alias('vov')])
        resampled_vols_spots = resampled_vols_spots.with_columns(
            [(pl.col('rv') * self._annualised_scaling_factor).alias('rv'),
             (((2.0 / 3.0) * pl.col('vov')).sqrt() * self._annualised_scaling_factor).alias('vov')]
        )
        resampled_vols_spots = resampled_vols_spots.sort(['underlying_name', 'timestamp'])
        ####################################### Aggregated Perps Features ##############################################
        self._perp_data = \
            pl.scan_parquet(
                source=[f'{target_path}/*/*/perpetuals/{date.strftime(DATE_FORMAT)}' for date in self._date_range])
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
            self._perp_data.group_by_dynamic(index_column='timestamp', every=self._freq, closed='left', label='left',
                                             group_by='underlying_name')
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

        ####################################### Aggregated SVIX Features ###############################################
        ## TO BE ADDED
        ############################################## Whole Network ###################################################
        self._master_table = self._perp_data.join(resampled_vols_spots,
                                                  on=['underlying_name', 'timestamp']).join(drawdown, on='timestamp')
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
        self.network_table = self._master_table.select(
            ['timestamp', 'perp_basis', 'underlying_name'] +
            [feature for feature in self._master_table.collect_schema().names() if uncertainty_type in feature]
        )


if __name__ == '__main__':
    data_reader_obj = DataReader(target_path='./', start_date='2025-01-01', end_date='2025-01-08')
