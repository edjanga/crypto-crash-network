import pdb
import argparse
from sklearn.covariance import graphical_lasso as glasso
from sklearn.metrics import average_precision_score, f1_score, accuracy_score, pair_confusion_matrix
import optuna
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
from joblib import Parallel, delayed
import pandas as pd
import polars as pl
import numpy as np
from data_centre.DataProcessing import DataReader
from config import DATE_FORMAT
optuna.logging.set_verbosity(optuna.logging.WARNING)
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def training_glasso(timestamp: pd.Timestamp, emp_corr: pd.DataFrame):
    timestamp_str = timestamp.strftime(" ".join([DATE_FORMAT, "%H:%M:%S"]))
    study = optuna.study.create_study(study_name=f'GLASSO Network Training: {timestamp_str}', direction='minimize')
    def objective(trial: optuna.trial):
        alpha = trial.suggest_float('alpha', 1.0, 5.0, log=True)
        try:
            corr, precision = glasso(emp_cov=emp_corr.to_numpy(dtype=float), alpha=alpha, max_iter=500, tol=1e-4)
        except FloatingPointError:
            return float('inf')
        sign, log_det = np.linalg.slogdet(precision)
        if sign <= 0:
            return float('inf')
        score = \
            -log_det + np.trace(corr @ precision) + alpha * np.sum(np.abs(precision - np.diag(np.diag(precision))))
        return score
    study.optimize(objective, n_trials=10, n_jobs=1)
    if study.best_value == float('inf'):
        print(f"WARNING: No alpha produced a usable precision matrix for {timestamp_str} -- skipping this window.")
        return timestamp, None
    print(f'Best parameters: {study.best_params}')
    print(f'Best value: {study.best_value}')
    return timestamp, study


def transfer_entropy_matrix(df: pd.DataFrame, n_bins: int = 5, lag: int = 1) -> pd.DataFrame:
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = ['_'.join(str(x) for x in col if str(x) != '') for col in data.columns]
    data = data.select_dtypes(include=np.number)
    discrete = pd.DataFrame(index=data.index)
    for col in data.columns:
        x = data[col]
        valid = x.dropna()
        try:
            bins = pd.qcut(valid, q=n_bins, labels=False, duplicates='drop')
            discrete.loc[valid.index, col] = bins
        except ValueError:
            ranks = valid.rank(method='average')
            discrete.loc[valid.index, col] = pd.qcut(ranks, q=n_bins, labels=False, duplicates='drop')
    discrete = discrete.astype('Int64')
    variables = discrete.columns
    n_variables = len(variables)
    te_matrix = np.zeros((n_variables, n_variables), dtype=float)

    def conditional_mutual_information(x, y, z):
        table_xyz = pd.DataFrame({'x': x, 'y': y, 'z': z}).dropna().value_counts().rename('count')
        if len(table_xyz) == 0:
            return np.nan
        total = table_xyz.sum()
        p_xyz = table_xyz / total
        p_xz = table_xyz.groupby(level=['x', 'z']).sum() / total
        p_yz = table_xyz.groupby(level=['y', 'z']).sum() / total
        p_z = table_xyz.groupby(level=['z']).sum() / total
        te = 0.0
        for (xi, yi, zi), pxyz in p_xyz.items():
            pxz = p_xz.loc[(xi, zi)]
            pyz = p_yz.loc[(yi, zi)]
            pz = p_z.loc[zi]
            te += pxyz * np.log((pxyz * pz) / (pxz * pyz))
        return float(te)
    for i, source in enumerate(variables):
        for j, target in enumerate(variables):
            if i == j:
                continue
            target_t = discrete[target]
            target_lag = target_t.shift(lag)
            source_lag = discrete[source].shift(lag)
            valid = pd.concat([target_t.rename('target'), source_lag.rename('source'), target_lag.rename('target_lag')],
                              axis=1).dropna()
            te_matrix[i, j] = conditional_mutual_information(valid['target'].astype(int),
                                                             valid['source'].astype(int),
                                                             valid['target_lag'].astype(int))
    return pd.DataFrame(te_matrix, index=variables, columns=variables)


class NetworkModel:
    def __init__(self, start_date: str, end_date: str):
        self.start_date = start_date
        self.end_date = end_date
        self._fitted_windows = {}

    def _train_glasso_per_timestamp(self, rolling_network_table_corr: pd.DataFrame,
                                    training_end_date: str, cpu_count: int = 1) -> None:
        training_date_range = rolling_network_table_corr.index.get_level_values(0).unique()
        training_date_range = training_date_range[:training_date_range.get_loc(training_end_date).start]
        with tqdm_joblib(tqdm(desc='GLASSO training windows', total=len(training_date_range))):
            results = Parallel(n_jobs=cpu_count, backend='loky')(
                delayed(training_glasso)(
                    timestamp,
                    rolling_network_table_corr.loc[rolling_network_table_corr.index.get_level_values(0) == timestamp, :]
                )
                for timestamp in training_date_range
            )
        self._fitted_windows = {ts: study for ts, study in results if study is not None}
        n_failed = len(results) - len(self._fitted_windows)
        if n_failed:
            print(f"NOTE: {n_failed}/{len(results)} windows produced no usable GLASSO fit "
                  f"(see WARNING messages above) and were skipped.")
        print(f"[Done] {len(self._fitted_windows)}/{len(results)} windows successfully trained.")
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script handling the modelling and the training of our '
                                                 'market simulator and our RL agent.')
    parser.add_argument('--target_path', type=str, help='Target directory to read data from.', default='../data_centre')
    parser.add_argument('--start_date', help='Start date', default='2025-01-01', type=str)
    parser.add_argument('--end_date', help='End date', default='2026-01-01', type=str)
    parser.add_argument('--training_end_date', help='Training end date', default='2025-09-01', type=str)
    parser.add_argument('--freq', help='Granularity to use for EDA', default='1h', type=str)
    parser.add_argument('--cpu_count', type=int, default=1,
                        help='Number of processes to use for the GLASSO training loop.')
    args = parser.parse_args()
    data_reader_obj = DataReader(target_path=args.target_path, start_date=args.start_date, end_date=args.end_date,
                                 freq=args.freq, drawdown_threshold=.15)
    data_reader_obj.uncertainty_type = 'rv'
    network_table = data_reader_obj.network_table.collect().to_pandas().set_index(['underlying_name', 'timestamp'])
    network_table = network_table.stack().reset_index([0, -1]).rename(columns={'level_2': 'features', 0: 'values'})
    network_table = pd.pivot(network_table, columns=['underlying_name', 'features'], values='values')
    date_range = pd.date_range(start=args.start_date, end=args.end_date, inclusive='left', freq='1D')
    rolling_network_table_corr = network_table.rolling(window=7 * data_reader_obj.intraday_periods,
                                                       closed='left').corr().dropna()
    # training_date_range = rolling_network_table_corr.index.get_level_values(0).unique()
    # training_date_range = training_date_range[:training_date_range.get_loc(args.training_end_date).start]
    # with tqdm_joblib(tqdm(desc='GLASSO training windows', total=len(training_date_range))):
    #     results = Parallel(n_jobs=args.cpu_count, backend='loky')(
    #         delayed(training_glasso)(
    #             timestamp,
    #             rolling_network_table_corr.loc[rolling_network_table_corr.index.get_level_values(0) == timestamp, :]
    #         )
    #         for timestamp in training_date_range
    #     )
    # fitted_windows = {ts: study for ts, study in results if study is not None}
    network_model_obj = NetworkModel(start_date=args.start_date, end_date=args.end_date)
    network_model_obj._train_glasso_per_timestamp(rolling_network_table_corr=rolling_network_table_corr,
                                                  training_end_date=args.training_end_date)
    pdb.set_trace()
