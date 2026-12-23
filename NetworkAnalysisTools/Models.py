from __future__ import annotations

import os
import pickle
import types
from sklearn.covariance import graphical_lasso as glasso
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import optuna
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
from config import DATE_FORMAT, DEVICE
from dataclasses import dataclass
from typing import Optional, Dict, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _nearest_psd_corr(corr: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    sym = (corr + corr.T) / 2
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.clip(eigvals, eps, None)
    psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


def training_glasso(timestamp: pd.Timestamp, emp_corr: pd.DataFrame):
    def flatten_col(col):
        return '_'.join(str(x) for x in col if str(x) != '') if isinstance(col, tuple) else str(col)

    row_node_ids = emp_corr.index.droplevel(0)
    diag = pd.Series([emp_corr.iloc[i][row_node_ids[i]] for i in range(len(emp_corr))], index=row_node_ids)
    alive_cols = diag[diag.notna()].index
    if len(alive_cols) < 2:
        print(f'WARNING: fewer than 2 nodes have complete data in this window -- skipping.')
        return timestamp, None
    row_mask = row_node_ids.isin(alive_cols)
    emp_corr = emp_corr.loc[row_mask, alive_cols]
    while emp_corr.isna().to_numpy().any():
        worst = emp_corr.isna().sum(axis=0).idxmax()
        keep = [c for c in emp_corr.columns if c != worst]
        if len(keep) < 2:
            print(f'WARNING: fewer than 2 nodes have complete pairwise data in this window -- skipping.')
            return timestamp, None
        row_node_ids = emp_corr.index.droplevel(0)
        emp_corr = emp_corr.loc[row_node_ids.isin(keep), keep]

    alive_cols = emp_corr.columns
    node_ids = [flatten_col(c) for c in alive_cols]
    emp_corr_np = _nearest_psd_corr(emp_corr.to_numpy(dtype=float))

    timestamp_str = timestamp.strftime(' '.join([DATE_FORMAT, "%H:%M:%S"]))
    study = optuna.study.create_study(study_name=f'GLASSO Network Training: {timestamp_str}', direction='minimize')

    def objective(trial: optuna.trial):
        alpha = trial.suggest_float('alpha', 1e-3, 1.0, log=True)
        try:
            corr, precision = glasso(emp_cov=emp_corr_np, alpha=alpha, max_iter=2_000, tol=1e-3)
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
        print(f'WARNING: No alpha produced a usable precision matrix for {timestamp_str} -- skipping this window.')
        return timestamp, None
    try:
        _, precision = glasso(emp_cov=emp_corr_np, alpha=study.best_params['alpha'], max_iter=2_000, tol=1e-3)
    except FloatingPointError:
        print(f"WARNING: refit at best alpha={study.best_params['alpha']:.4f} failed to converge to an SPD "
              f"result for {timestamp_str} -- skipping this window.")
        return timestamp, None
    diag = np.diag(precision)
    if not (np.isfinite(precision).all() and (diag > 0).all()):
        print(f"WARNING: the GLASSO precision matrix for {timestamp_str} has a non-positive or non-finite diagonal "
              f"(fit at alpha={study.best_params['alpha']:.4f} did not converge) -- skipping this window.")
        return timestamp, None
    partial_corr = -precision / np.sqrt(np.outer(diag, diag))
    np.fill_diagonal(partial_corr, 0.0)
    study.set_user_attr('partial_corr', partial_corr.tolist())
    study.set_user_attr('node_ids', node_ids)
    return timestamp, study


def _adaptive_n_bins(n_obs: int, max_bins: int = 5, min_count_per_cell: int = 5) -> int:
    """
    Transfer entropy here is estimated via a discretized conditional mutual information
    over a (source, target, target_lag) joint table with n_bins**3 possible cells. With too
    few observations relative to that cell count, the empirical distribution is dominated by
    sampling noise rather than real structure (e.g. n_bins=5 -> 125 cells needs FAR more than
    the ~24 hourly points a single day provides). This shrinks n_bins so that, on average,
    each joint cell has at least `min_count_per_cell` observations, rather than silently
    returning a high-variance estimate.
    """
    if n_obs <= 0:
        return 2
    max_feasible = int((n_obs / min_count_per_cell) ** (1 / 3))
    return int(np.clip(max_feasible, 2, max_bins))


def _te_from_codes(x: np.ndarray, y: np.ndarray, z: np.ndarray, b: int) -> np.ndarray:
    """
    Plug-in conditional mutual information I(x ; y | z) in nats for discretised series with `b`
    bins. `y` may be 1-D (one value returned) or 2-D with one source series per row (one value per
    row), so the surrogate sources of a pair are evaluated in a single pass.
    """
    y2 = np.atleast_2d(y)
    S, n = y2.shape
    codes = (x + z * b * b)[None, :] + y2 * b + (np.arange(S) * b ** 3)[:, None]
    c = np.bincount(codes.ravel(), minlength=S * b ** 3).reshape(S, b, b, b).astype(float)   # [s, z, y, x]
    c_z = c.sum(axis=(2, 3), keepdims=True)
    c_xz = c.sum(axis=2, keepdims=True)
    c_yz = c.sum(axis=3, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        # the 1/n factors cancel inside the log; empty cells contribute 0
        terms = np.where(c > 0, (c / n) * np.log((c * c_z) / (c_xz * c_yz)), 0.0)
    return np.maximum(terms.sum(axis=(1, 2, 3)), 0.0)


EDGE_FILTERS = ('quantile', 'fdr', 'bonferroni')
PVALUE_METHODS = ('empirical', 'normal')


def benjamini_hochberg(p_values: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of the hypotheses rejected by the Benjamini-Hochberg step-up procedure at FDR level q
    (NaN p-values are never rejected and do not count among the tests)."""
    shape = np.shape(p_values)
    p = np.asarray(p_values, dtype=float).ravel()
    keep = np.zeros(p.shape, dtype=bool)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return keep.reshape(shape)
    order = ok[np.argsort(p[ok], kind='stable')]
    below = p[order] <= q * np.arange(1, m + 1) / m
    if below.any():
        keep[order[:np.flatnonzero(below).max() + 1]] = True
    return keep.reshape(shape)


def transfer_entropy_matrix_numpy(df: pd.DataFrame, n_bins: int = 5, lag: int = 1,
                                  min_count_per_cell: int = 5, min_obs: int = 30,
                                  n_surrogates: int = 0, surrogate_quantile: float = 0.95,
                                  seed: int = 0, edge_filter: str = 'quantile', fdr_q: float = 0.05,
                                  pvalue_method: str = 'empirical', return_pvalues: bool = False,
                                  surrogate_block: int = 1):
    """
    Discretized transfer entropy TE_{i -> j} = I(X_j,t ; X_i,t-lag | X_j,t-lag), in nats.

    Entry [i, j] is the TE from source i to target j. Pairs with fewer than `min_obs`
    jointly-valid observations are left at 0 ("no evidence of an edge").

    n_surrogates > 0 -> EFFECTIVE transfer entropy with a noise floor (Marschinski & Kantz, 2002).
    The plug-in estimator is biased upwards: on a finite sample it is positive for every pair, even
    between unrelated series. For each pair the source series is therefore shuffled in time
    `n_surrogates` times, which destroys any source -> target dependence while keeping both
    marginal distributions and the target's own dynamics. The edge is kept only if its TE exceeds
    the `surrogate_quantile` quantile of the shuffled values, and its weight is the excess over the
    shuffled mean, TE - mean(TE_shuffled); every other edge is set to exactly 0. The graph is then
    sparse: an edge means "more flow than chance produces on this sample".

    edge_filter: how an edge is declared significant (only used when n_surrogates > 0).
        'quantile'   (default, the original rule) TE above the `surrogate_quantile` quantile of its own
                     shuffles: every edge is screened separately at level 1 - surrogate_quantile, so with
                     m = n(n - 1) edges about (1 - surrogate_quantile) * m spurious edges per graph survive
                     when no flow is real.
        'fdr'        Benjamini-Hochberg across all the edges of the graph at false-discovery rate `fdr_q`,
                     applied to the surrogate p-values of the edges.
        'bonferroni' every edge at level fdr_q / m (family-wise error control, the most conservative).
    pvalue_method: the p-value of an edge under the shuffle null.
        'empirical'  (1 + #{shuffled TE >= TE}) / (n_surrogates + 1). Exact under the null, but never below
                     1 / (n_surrogates + 1): with m edges, Benjamini-Hochberg can keep an edge only if
                     1 / (n_surrogates + 1) <= fdr_q * k / m for some k, so 'fdr' needs a few hundred
                     shuffles or more, and 'bonferroni' needs n_surrogates >= m / fdr_q.
        'normal'     one-sided normal tail of (TE - mean) / sd of the shuffled values: resolves small p-values
                     with few shuffles, but the shuffle distribution of TE is right-skewed, so these p-values are
                     too small: on independent series FDR at 5% with them keeps a spurious edge in about half of
                     the graphs (main.py --null_network). Use 'empirical' with enough shuffles.
    The weight of a kept edge is always TE - mean(shuffled TE), as above.
    return_pvalues: also return the matrix of edge p-values (NaN where the edge was not tested), i.e.
        (te_df, p_df) instead of te_df.
    surrogate_block: 1 (default) shuffles the source observation by observation, which also destroys its own
        autocorrelation; b > 1 permutes whole blocks of b consecutive observations (the last, shorter block stays in
        place), which keeps the source's dependence within a block, so that persistence alone is less likely to make a
        pair look significant.
    """
    if edge_filter not in EDGE_FILTERS:
        raise ValueError(f"edge_filter must be one of {EDGE_FILTERS} (got {edge_filter!r})")
    if pvalue_method not in PVALUE_METHODS:
        raise ValueError(f"pvalue_method must be one of {PVALUE_METHODS} (got {pvalue_method!r})")
    if lag < 1:
        raise ValueError(f"lag must be >= 1 (got {lag})")
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = ['_'.join(str(x) for x in col if str(x) != '') for col in data.columns]
    data = data.select_dtypes(include=np.number)

    n_obs = len(data.dropna(how='all'))
    effective_n_bins = _adaptive_n_bins(n_obs, max_bins=n_bins, min_count_per_cell=min_count_per_cell)

    columns = data.columns
    n_vars = len(columns)
    raw_arr = data.to_numpy(dtype=float)
    te_matrix = np.zeros((n_vars, n_vars), dtype=float)
    p_matrix = np.full((n_vars, n_vars), np.nan)

    def result():
        te_df = pd.DataFrame(te_matrix, index=columns, columns=columns)
        return (te_df, pd.DataFrame(p_matrix, index=columns, columns=columns)) if return_pvalues else te_df

    if raw_arr.shape[0] <= lag or n_vars < 2:
        return result()

    # Quantile binning per column (0 .. effective_n_bins-1), NaNs tracked by valid_mask.
    discrete_arr = np.zeros_like(raw_arr, dtype=np.int64)
    valid_mask = np.isfinite(raw_arr)
    for c in range(n_vars):
        v_mask = valid_mask[:, c]
        if not np.any(v_mask):
            continue
        vals = raw_arr[v_mask, c]
        quantiles = np.percentile(vals, np.linspace(0, 100, effective_n_bins + 1))
        discrete_arr[v_mask, c] = np.clip(np.digitize(vals, quantiles[1:-1]), 0, effective_n_bins - 1)

    b = effective_n_bins
    rng = np.random.default_rng(seed)
    for i in range(n_vars):          # source
        for j in range(n_vars):      # target
            if i == j:
                continue
            combined_valid = valid_mask[lag:, j] & valid_mask[:-lag, i] & valid_mask[:-lag, j]
            n_samples = int(combined_valid.sum())
            if n_samples < min_obs:
                continue
            x = discrete_arr[lag:, j][combined_valid]    # target_t
            y = discrete_arr[:-lag, i][combined_valid]   # source_{t-lag}
            z = discrete_arr[:-lag, j][combined_valid]   # target_{t-lag}
            if n_surrogates <= 0:
                te_matrix[i, j] = float(_te_from_codes(x, y, z, b)[0])
                continue
            shuffled = rng.permuted(np.tile(y, (n_surrogates, 1)), axis=1) if surrogate_block <= 1 else \
                y[_block_permutations(len(y), int(surrogate_block), n_surrogates, rng)]
            values = _te_from_codes(x, np.vstack([y[None, :], shuffled]), z, b)
            te, null = float(values[0]), values[1:]
            excess = max(0.0, te - float(null.mean()))
            if pvalue_method == 'empirical':
                p_matrix[i, j] = (1.0 + float(np.sum(null >= te))) / (len(null) + 1.0)
            else:
                sd = float(null.std(ddof=1)) if len(null) > 1 else 0.0
                p_matrix[i, j] = float(_normal_sf((te - null.mean()) / sd)) if sd > 0 else float(te <= null.mean())
            if edge_filter == 'quantile':
                if te > np.quantile(null, surrogate_quantile):
                    te_matrix[i, j] = excess
            else:
                te_matrix[i, j] = excess           # provisional: filtered on the whole graph below
    if n_surrogates > 0 and edge_filter != 'quantile':
        tested = np.isfinite(p_matrix)
        m = int(tested.sum())
        keep = benjamini_hochberg(p_matrix, fdr_q) if edge_filter == 'fdr' else \
            (tested & (np.nan_to_num(p_matrix, nan=1.0) <= fdr_q / max(m, 1)))
        te_matrix[~keep] = 0.0
    return result()


def _block_permutations(n: int, block: int, n_surrogates: int, rng: np.random.Generator) -> np.ndarray:
    """(n_surrogates, n) indices: blocks of `block` consecutive positions in random order, the remainder at the end."""
    n_blocks = n // block
    if n_blocks < 2:
        return np.tile(np.arange(n), (n_surrogates, 1))
    order = np.argsort(rng.random((n_surrogates, n_blocks)), axis=1)
    idx = (order[:, :, None] * block + np.arange(block)[None, None, :]).reshape(n_surrogates, n_blocks * block)
    tail = np.tile(np.arange(n_blocks * block, n), (n_surrogates, 1))
    return np.hstack([idx, tail])


def _normal_sf(z) -> np.ndarray:
    """Upper tail of the standard normal (no scipy dependency at import time)."""
    from math import erfc, sqrt
    return np.vectorize(lambda v: 0.5 * erfc(v / sqrt(2.0)))(np.asarray(z, dtype=float))


# Single public name used by the rest of the pipeline. (The old pandas implementation that
# used to live here, commented out, was the only definition of `transfer_entropy_matrix`, so
# every call site raised NameError -- which a bare `except Exception` then silently turned
# into "no TE data" for every timestamp.)
transfer_entropy_matrix = transfer_entropy_matrix_numpy


def graph_entropy(te_matrix: np.ndarray, top_k: Optional[int] = None, normalise: str = 'support') -> float:
    """
    H(G) = mean over nodes with positive outflow of the normalised Shannon entropy of the
    node's outgoing-flow distribution: -sum_j p_ij log p_ij / log d_i, with d_i the number of
    targets with p_ij > 0 (a node with d_i <= 1 contributes 0). H is in [0, 1].

    top_k: if given, only each node's `top_k` largest outgoing edges are kept (the rest are set
    to zero and the row is renormalised) before the entropy is taken, so H measures how evenly a
    node spreads its flow over its STRONGEST links rather than over every pair, most of which
    carry only estimation noise. None keeps every edge.

    normalise: 'support' (default) divides a node's entropy by log d_i, as above. 'size' divides by
    log(n - 1), the entropy of flow spread evenly over EVERY other node. On a dense graph the two
    are identical (d_i = n - 1). On a sparse graph (noise-floor filtered) they differ: under
    'support' a node with two equal edges scores 1, the same as a node feeding all the others
    equally; under 'size' it scores log 2 / log(n - 1), so H measures how DIFFUSE the significant
    flow is -- how many targets it reaches as well as how evenly. 'size' is also what makes a
    realised sparse graph comparable with its (dense) model forecast.
    """
    if normalise not in ('support', 'size'):
        raise ValueError(f"normalise must be 'support' or 'size' (got {normalise!r})")
    te = te_matrix.copy().astype(float)
    np.fill_diagonal(te, 0.0)
    if top_k is not None and 0 < top_k < te.shape[1] - 1:
        # zero everything below each row's top_k-th largest entry
        kth = np.partition(te, -top_k, axis=1)[:, -top_k][:, None]
        te = np.where(te >= kth, te, 0.0)
        # ties at the threshold could keep more than top_k entries: trim to exactly top_k
        over = np.where((te > 0).sum(axis=1) > top_k)[0]
        for i in over:
            keep = np.argsort(-te[i], kind='stable')[:top_k]
            row = np.zeros_like(te[i]); row[keep] = te[i, keep]; te[i] = row
    out_flow = te.sum(axis=1)
    v_plus = np.where(out_flow > 0)[0]
    if len(v_plus) == 0:
        return float('nan')
    node_entropies = np.zeros(len(v_plus))
    for idx, i in enumerate(v_plus):
        p_i = te[i] / out_flow[i]
        d_i = int((p_i > 0).sum())
        if d_i <= 1:
            node_entropies[idx] = 0.0
            continue
        p_nonzero = p_i[p_i > 0]
        denom = np.log(d_i) if normalise == 'support' else np.log(max(te.shape[1] - 1, 2))
        node_entropies[idx] = -np.sum(p_nonzero * np.log(p_nonzero)) / denom
    return float(node_entropies.mean())


def lagged_dependence_graphs(values: np.ndarray, lag: int = 1, q: float = 0.05) -> Dict[str, np.ndarray]:
    """
    Two directed lagged-dependence graphs on one estimation window (rows = time, columns = series), the closer
    network benchmarks of the transfer-entropy graph (same window, same lag, same multiple-testing control):

        lagcorr  [i, j] = |corr(x_i,t-lag , x_j,t)|        kept when the Fisher-z test rejects zero correlation
        granger  [i, j] = partial R^2 of x_i,t-lag in the regression of x_j,t on (1, x_j,t-lag, x_i,t-lag),
                          kept when the F-test of its coefficient rejects (pairwise Granger causality, one lag)

    In both graphs the n(n - 1) edges of the window are tested together with Benjamini-Hochberg at FDR q, as the
    'fdr' edge test of the transfer-entropy graph. Edges that are not kept are 0; the diagonal is 0.
    Columns with a missing value in the window must be removed by the caller.
    """
    from scipy import stats as _stats
    x = np.asarray(values, dtype=float)
    n_obs, n = x.shape
    m = n_obs - lag
    out = {'lagcorr': np.zeros((n, n)), 'granger': np.zeros((n, n))}
    if n < 2 or m < 10:
        return out
    past, now = x[:-lag], x[lag:]
    past_c, now_c = past - past.mean(axis=0), now - now.mean(axis=0)
    sd_p, sd_n = past_c.std(axis=0), now_c.std(axis=0)
    ok_p, ok_n = sd_p > 0, sd_n > 0
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (past_c.T @ now_c) / m / np.outer(np.where(ok_p, sd_p, 1.0), np.where(ok_n, sd_n, 1.0))
    r[~ok_p, :] = np.nan
    r[:, ~ok_n] = np.nan
    np.fill_diagonal(r, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(max(m - 3, 1))
    p_corr = 2 * _stats.norm.sf(np.abs(z))
    keep = benjamini_hochberg(p_corr, q)
    out['lagcorr'] = np.where(keep, np.abs(np.nan_to_num(r)), 0.0)
    # pairwise Granger: residualise the target and the candidate cause on (1, own lag of the target)
    p_gr, r2 = np.full((n, n), np.nan), np.zeros((n, n))
    df_resid = m - 3
    for j in range(n):
        if not ok_n[j]:
            continue
        design = np.column_stack([np.ones(m), past[:, j]])
        coef, *_ = np.linalg.lstsq(design, now[:, j], rcond=None)
        e = now[:, j] - design @ coef
        rss_r = float(e @ e)
        if rss_r <= 0:
            continue
        coef_u, *_ = np.linalg.lstsq(design, past, rcond=None)
        u = past - design @ coef_u                                  # every candidate cause at once (columns)
        uu, ue = (u * u).sum(axis=0), u.T @ e
        with np.errstate(invalid='ignore', divide='ignore'):
            gain = np.where(uu > 1e-12, ue ** 2 / uu, 0.0)          # reduction of the residual sum of squares
            rss_u = np.maximum(rss_r - gain, 1e-300)
            F = gain / (rss_u / df_resid)
        for i in range(n):
            if i != j and uu[i] > 1e-12:
                p_gr[i, j] = float(_stats.f.sf(F[i], 1, df_resid))
                r2[i, j] = gain[i] / rss_r
    keep = benjamini_hochberg(p_gr, q)
    out['granger'] = np.where(keep, r2, 0.0)
    return out


def _align_series(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """`series` (timestamp index) reindexed on `index`, after putting both in the same time zone."""
    out = series.copy()
    if index.tz is not None:
        out.index = out.index.tz_localize(index.tz) if out.index.tz is None else out.index.tz_convert(index.tz)
    elif out.index.tz is not None:
        out.index = out.index.tz_convert('UTC').tz_localize(None)
    out = out[~out.index.duplicated(keep='last')]
    return out.reindex(index)


def network_density(graph: np.ndarray) -> float:
    """Share of the n(n - 1) possible directed edges with a positive weight."""
    g = np.array(graph, dtype=float)
    np.fill_diagonal(g, 0.0)
    n = g.shape[0]
    return float((g > 0).sum() / max(n * (n - 1), 1))


def precrash_statistic(te_normal: np.ndarray, te_candidate: np.ndarray) -> float:
    """
    Entropy-increase crash statistic.

    T > 0  <=>  H(G_candidate) > H(G_normal).
    Under the pipeline's hypothesis, a positive T is therefore more
    crash-like.
    """
    return graph_entropy(te_candidate) - graph_entropy(te_normal)


def build_node_vocabulary(alive_node_ids: Sequence[Sequence[str]]) -> Dict[str, int]:
    vocab = {}
    for ids_at_tau in alive_node_ids:
        for node_id in ids_at_tau:
            if node_id not in vocab:
                vocab[node_id] = len(vocab)
    return vocab


def scatter_to_global(matrix: np.ndarray, alive_ids: Sequence[str],
                      node_id_to_idx: Dict[str, int], n_max: int) -> np.ndarray:
    out = np.zeros((n_max, n_max), dtype=matrix.dtype)
    global_idx = np.array([node_id_to_idx[nid] for nid in alive_ids])
    out[np.ix_(global_idx, global_idx)] = matrix
    return out


def build_alive_mask(alive_ids: Sequence[str], node_id_to_idx: Dict[str, int], n_max: int) -> np.ndarray:
    mask = np.zeros(n_max, dtype=np.float32)
    for nid in alive_ids:
        mask[node_id_to_idx[nid]] = 1.0
    return mask


def build_adjacency_from_te(te_matrix: np.ndarray, node_mask: np.ndarray, top_k_edges_per_node: int = 3) -> np.ndarray:
    n = te_matrix.shape[0]
    alive = node_mask > 0
    a = np.zeros_like(te_matrix)
    for i in range(n):
        if not alive[i]:
            continue
        row = te_matrix[i].copy()
        row[~alive] = -np.inf
        row[i] = -np.inf
        top_idx = np.argsort(-row)[:top_k_edges_per_node]
        for j in top_idx:
            if np.isfinite(te_matrix[i, j]) and te_matrix[i, j] > 0 and alive[j]:
                a[i, j] = te_matrix[i, j]
    a = a + np.eye(n) * node_mask
    a = a * np.outer(node_mask, node_mask)  # defensive final mask
    row_sums = a.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return a / row_sums


def build_node_features_from_partial_corr(partial_corr: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    return partial_corr * node_mask[:, None]


def enable_dropout(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def mc_dropout_predict(model: nn.Module, loader, device, n_samples: int = 30):
    model.eval()
    enable_dropout(model)
    all_probs = []
    all_targets = None
    with torch.no_grad():
        for _ in range(n_samples):
            probs, targets = [], []
            for adjacency, features, masks, targets_b in loader:
                adjacency, features, masks = adjacency.to(device), features.to(device), masks.to(device)
                logits = model(adjacency, features, masks)
                probs.append(torch.sigmoid(logits).cpu().numpy())
                targets.append(targets_b.numpy())
            all_probs.append(np.concatenate(probs))
            if all_targets is None:
                all_targets = np.concatenate(targets)
    all_probs = np.stack(all_probs)                # (n_samples, n_examples)
    mean_prob = all_probs.mean(axis=0)
    std_prob = all_probs.std(axis=0)                # epistemic uncertainty proxy
    return {'mean_prob': mean_prob, 'std_prob': std_prob, 'targets': all_targets, 'all_probs': all_probs}


def reconstruct_candidate_graph(node_states: np.ndarray, node_mask: np.ndarray,
                                te_decoder: Optional['DirectedTEDecoder'] = None) -> np.ndarray:
    """Compatibility helper for a trained DirectedTEDecoder; prefer TGNN.forecast_graph()."""
    if te_decoder is None:
        raise RuntimeError("A trained DirectedTEDecoder is required.")
    te_decoder.eval()
    with torch.no_grad():
        z = torch.as_tensor(node_states, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        m = torch.as_tensor(node_mask, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        return te_decoder(z, m)[0].cpu().numpy()


@dataclass
class GraphSnapshot:
    adjacency: torch.Tensor
    node_features: torch.Tensor
    node_mask: torch.Tensor
    te_graph: torch.Tensor  # row-normalized RAW TE; this is the t+1 forecast target


def _te_graph_or_error(network_table, timestamp, lag, window_bars, n_surrogates, edge_filter, fdr_q, pvalue_method,
                       surrogate_block=1):
    """One transfer-entropy graph for the parallel build in NetworkModel.train (the error is returned, not raised)."""
    try:
        return NetworkModel._te_matrix_for_timestamp(network_table, timestamp, lag=lag, lookback_periods=window_bars,
                                                     n_surrogates=n_surrogates, edge_filter=edge_filter, fdr_q=fdr_q,
                                                     pvalue_method=pvalue_method, surrogate_block=surrogate_block)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return exc


def rolling_correlations(network_table: pd.DataFrame, window_bars: int, graph_freq: Optional[str] = None) -> pd.DataFrame:
    """
    Correlation matrix of the `window_bars` rows strictly before each timestamp (stacked: one row per timestamp and
    series), on the graph grid when `graph_freq` is given. A series with a missing value in a window (a day without
    option chains, a gap in the perpetuals) has NaN correlations there; only the rows that are ENTIRELY missing are
    dropped, so the graph of that hour is still built on the other series (training_glasso and the transfer-entropy
    step keep the fully observed nodes of each window). Dropping every row with any NaN, as before, removed the whole
    graph of every hour whose window touched a gap in a single series.
    """
    corr = network_table.rolling(window=window_bars, closed='left').corr().dropna(how='all')
    if graph_freq is not None:
        # keep the timestamps on the graph grid only (e.g. every full hour of a 5-minute table)
        level0 = corr.index.get_level_values(0)
        corr = corr.loc[level0 == level0.floor(pd.to_timedelta(graph_freq))]
    return corr


class TemporalGraphDataset(torch.utils.data.Dataset):
    def __init__(self, te_matrices, partial_corr_matrices, alive_node_ids, crash_labels,
                L: int, top_k_edges_per_node: int = 3):
        assert len(te_matrices) == len(partial_corr_matrices) == len(alive_node_ids) == len(crash_labels), \
            "te_matrices, partial_corr_matrices, alive_node_ids, and crash_labels must " \
            "all be the same length and share the same time index."
        for tau, (te, pc, ids) in enumerate(zip(te_matrices, partial_corr_matrices, alive_node_ids)):
            n_alive = len(ids)
            assert te.shape == (n_alive, n_alive), \
                f"tau={tau}: te_matrices[{tau}].shape={te.shape} doesn't match len(alive_node_ids[{tau}])={n_alive}"
            assert pc.shape == (n_alive, n_alive), \
                f"tau={tau}: partial_corr_matrices[{tau}].shape={pc.shape} doesn't match len(alive_node_ids[{tau}])={n_alive}"
        self.L = L
        self.node_id_to_idx = build_node_vocabulary(alive_node_ids)
        self.n_max_nodes = len(self.node_id_to_idx)
        self.snapshots = []
        for te, pc, ids in zip(te_matrices, partial_corr_matrices, alive_node_ids):
            mask = build_alive_mask(ids, self.node_id_to_idx, self.n_max_nodes)
            te_global = scatter_to_global(te, ids, self.node_id_to_idx, self.n_max_nodes)
            pc_global = scatter_to_global(pc, ids, self.node_id_to_idx, self.n_max_nodes)
            te_target = _row_normalize_te(te_global, mask)
            self.snapshots.append(GraphSnapshot(
                adjacency=torch.tensor(build_adjacency_from_te(te_global, mask, top_k_edges_per_node),
                                       dtype=torch.float32),
                node_features=torch.tensor(build_node_features_from_partial_corr(pc_global, mask),
                                           dtype=torch.float32),
                node_mask=torch.tensor(mask, dtype=torch.float32),
                te_graph=torch.tensor(te_target, dtype=torch.float32),
            ))
        self.labels = np.asarray(crash_labels, dtype=np.float32)
        self.n_samples = len(self.snapshots) - L
        if self.n_samples <= 0:
            raise ValueError(f"Need more than L={L} timesteps to form even one window "
                            f"(got {len(self.snapshots)} timesteps).")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, i):
        window = self.snapshots[i:i + self.L]
        target = self.labels[i + self.L]
        return window, torch.tensor(target, dtype=torch.float32)


def collate_graph_sequences(batch):
    windows, targets = zip(*batch)
    adjacency = torch.stack([torch.stack([snap.adjacency for snap in w]) for w in windows])
    features = torch.stack([torch.stack([snap.node_features for snap in w]) for w in windows])
    masks = torch.stack([torch.stack([snap.node_mask for snap in w]) for w in windows])
    targets = torch.stack(targets)
    return adjacency, features, masks, targets


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.linear(torch.matmul(a_hat, x)))
        return h * mask.unsqueeze(-1)


class GraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * n_layers
        self.layers = nn.ModuleList([GraphConvLayer(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, mask: torch.Tensor,
               return_node_states: bool = False):
        h = x
        for layer in self.layers:
            h = self.dropout(layer(h, a_hat, mask))
        n_alive = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / n_alive
        if return_node_states:
            return pooled, h          # h: (batch, n_nodes, hidden_dim), pre-pooling
        return pooled


class TGNN(nn.Module):
    """
    Temporal GNN for the explicit one-step-ahead task.

    Input: graphs G_{t-L+1}, ..., G_t.
    Outputs:
      1) P(Y_{t+1}=1), and
      2) a forecast G_hat_{t+1} of the directed, row-normalized TE graph.

    The graph forecast is trained jointly with the crash classifier, so the candidate
    graph used by the PreCrash statistic is genuinely a forecast of the next state rather
    than a post-hoc reconstruction of the current state.

    graph_forecast_mode:
      'residual' (default) -- G_hat_{t+1} = rowsoftmax(log(G_t + eps) + delta), where G_t is
          the last input's TE graph and delta is learned (initialised at 0, i.e. the forecast
          starts as smoothed persistence). The target TE graph at t+1 shares all but one
          lookback row with G_t, so persistence is an extremely strong baseline; a direct
          decoder collapses to a near-uniform (maximum-entropy) forecast, which makes H(G_hat)
          -- and therefore T -- essentially constant.
      'direct' -- decode node states straight to a row-normalised graph.
    """
    def __init__(self, n_nodes: int, node_feature_dim: int, gnn_hidden_dim: int = 32,
                 gnn_layers: int = 2, gru_hidden_dim: int = 64, dropout: float = 0.1,
                 graph_forecast_mode: str = 'residual'):
        super().__init__()
        if graph_forecast_mode not in ('residual', 'direct'):
            raise ValueError(f"graph_forecast_mode must be 'residual' or 'direct' (got {graph_forecast_mode!r})")
        self.graph_forecast_mode = graph_forecast_mode
        self.encoder = GraphEncoder(node_feature_dim, gnn_hidden_dim, gnn_layers, dropout)
        self.gru = nn.GRU(input_size=gnn_hidden_dim, hidden_size=gru_hidden_dim, batch_first=True)
        self.node_gru = nn.GRU(input_size=gnn_hidden_dim, hidden_size=gnn_hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(gru_hidden_dim, 1))
        # In residual mode the decoder also sees, for every edge, where the edge currently stands and
        # how it has been moving (see _edge_history_features). Without these it can only add an
        # adjustment that ignores the edge's current weight, which cannot express even the simplest
        # improvement on persistence (pulling an unusually strong / weak edge back towards its usual level).
        self.graph_decoder = DirectedTEDecoder(gnn_hidden_dim, hidden_dim=max(32, 2 * gnn_hidden_dim),
                                               dropout=dropout, zero_init=(graph_forecast_mode == 'residual'),
                                               n_pair_features=3 if graph_forecast_mode == 'residual' else 0)
        # One learned identity vector per node, added to the predicted node states before the graph
        # decoder. The decoder scores an edge i -> j from the pair (z_i, z_j); when the predicted
        # states are (near-)identical across nodes every edge gets the same score, which cancels in
        # the row normalisation, so the forecast cannot move away from the last observed graph.
        # The identity vectors make every pair distinguishable.
        self.node_identity = nn.Embedding(n_nodes, gnn_hidden_dim)
        nn.init.normal_(self.node_identity.weight, std=1.0)

    def _encode_sequence(self, adjacency, node_features, node_mask):
        b, l, n, f = node_features.shape
        flat_adj = adjacency.reshape(b * l, n, n)
        flat_feat = node_features.reshape(b * l, n, f)
        flat_mask = node_mask.reshape(b * l, n)
        pooled, node_states = self.encoder(flat_feat, flat_adj, flat_mask, return_node_states=True)
        pooled_seq = pooled.reshape(b, l, -1)
        node_seq = node_states.reshape(b, l, n, -1)
        return pooled_seq, node_seq

    def _predict_node_states(self, node_seq: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # Temporal node representation: each node's history is propagated independently.
        # Dead nodes are masked at every step, so node birth/death does not leak stale hidden
        # states into a later forecast.
        b, l, n, d = node_seq.shape
        h = torch.zeros(1, b * n, d, device=node_seq.device, dtype=node_seq.dtype)
        for tau in range(l):
            x_tau = node_seq[:, tau].reshape(b * n, 1, d)
            _, h = self.node_gru(x_tau, h)
            alive_tau = node_mask[:, tau].reshape(b * n).view(1, b * n, 1)
            h = h * alive_tau
        return h.squeeze(0).reshape(b, n, d)

    @staticmethod
    def _edge_history_features(history: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """
        Edge-level inputs from the observed graphs G_{t-L+1..t} of the window (b, L, n, n):
          log weight of the edge now, its last one-step change, and its gap to the window average
          (all in logs). Only graphs up to t are used.
        """
        log_now = torch.log(history[:, -1] + eps)
        log_prev = torch.log(history[:, -2] + eps) if history.size(1) > 1 else log_now
        log_mean = torch.log(history.mean(dim=1) + eps)
        return torch.stack([log_now, log_now - log_prev, log_now - log_mean], dim=-1)

    def encode(self, adjacency: torch.Tensor, node_features: torch.Tensor, node_mask: torch.Tensor):
        """Return (sequence embedding h_n: (b, gru_hidden), predicted node states: (b, n, d))."""
        pooled_seq, node_seq = self._encode_sequence(adjacency, node_features, node_mask)
        _, h_n = self.gru(pooled_seq)
        return h_n.squeeze(0), self._predict_node_states(node_seq, node_mask)

    def forward(self, adjacency: torch.Tensor, node_features: torch.Tensor,
                node_mask: torch.Tensor, return_graph_forecast: bool = False,
                prev_graph: Optional[torch.Tensor] = None):
        pooled_seq, node_seq = self._encode_sequence(adjacency, node_features, node_mask)
        _, h_n = self.gru(pooled_seq)
        logits = self.head(h_n.squeeze(0)).squeeze(-1)
        if not return_graph_forecast:
            return logits
        predicted_node_states = self._predict_node_states(node_seq, node_mask)
        predicted_node_states = (predicted_node_states + self.node_identity.weight.unsqueeze(0)) \
            * node_mask[:, -1].unsqueeze(-1)
        if self.graph_forecast_mode == 'residual':
            if prev_graph is None:
                raise ValueError("graph_forecast_mode='residual' needs prev_graph (the observed TE graphs of "
                                 "the window, (b, L, n, n), or at least the last one, (b, n, n)).")
            history = prev_graph if prev_graph.dim() == 4 else prev_graph.unsqueeze(1)
            graph_forecast = self.graph_decoder(predicted_node_states, node_mask[:, -1], prior=history[:, -1],
                                                pair_features=self._edge_history_features(history))
        else:
            graph_forecast = self.graph_decoder(predicted_node_states, node_mask[:, -1])
        return logits, graph_forecast

    def forecast_graph(self, adjacency: torch.Tensor, node_features: torch.Tensor,
                       node_mask: torch.Tensor, prev_graph: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the forecast G_hat_{t+1} for the one-step-ahead target."""
        _, graph_forecast = self.forward(adjacency, node_features, node_mask, return_graph_forecast=True,
                                         prev_graph=prev_graph)
        return graph_forecast

    def set_dropout_p(self, p: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p


class TGNNEnsemble(nn.Module):
    """Average of several trained TGNNs: mean logit of the crash head and mean graph forecast (rows still sum to
    one). encode() returns the first member's embeddings (used only by the embedding diagnostics)."""
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, adjacency, node_features, node_mask, return_graph_forecast: bool = False, prev_graph=None):
        outs = [m(adjacency, node_features, node_mask, return_graph_forecast=return_graph_forecast,
                  prev_graph=prev_graph) for m in self.members]
        if not return_graph_forecast:
            return torch.stack(outs).mean(dim=0)
        return torch.stack([o[0] for o in outs]).mean(dim=0), torch.stack([o[1] for o in outs]).mean(dim=0)

    def forecast_graph(self, adjacency, node_features, node_mask, prev_graph=None):
        return self.forward(adjacency, node_features, node_mask, return_graph_forecast=True, prev_graph=prev_graph)[1]

    def encode(self, adjacency, node_features, node_mask):
        return self.members[0].encode(adjacency, node_features, node_mask)

    def set_dropout_p(self, p: float) -> None:
        for m in self.members:
            m.set_dropout_p(p)


class DirectedTEDecoder(nn.Module):
    """Decode predicted node states into a directed, non-negative, row-normalized TE graph.

    Without `prior`: softplus scores, row-normalised (dense; every alive off-diagonal entry > 0).
    With `prior` (residual mode): masked row-softmax of log(prior + prior_eps) + raw scores, so
    the output equals the smoothed prior when the scores are zero.
    `pair_features` (b, n, n, F): optional edge-level inputs appended to the node-pair inputs.
    """
    def __init__(self, embedding_dim: int, hidden_dim: int = 64, dropout: float = 0.1,
                 zero_init: bool = False, prior_eps: float = 1e-3, n_pair_features: int = 0):
        super().__init__()
        self.prior_eps = prior_eps
        self.n_pair_features = n_pair_features
        self.net = nn.Sequential(
            nn.Linear(3 * embedding_dim + n_pair_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, node_states: torch.Tensor, node_mask: torch.Tensor,
                prior: Optional[torch.Tensor] = None,
                pair_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        zi = node_states.unsqueeze(2)
        zj = node_states.unsqueeze(1)
        parts = [zi.expand(-1, -1, zj.size(2), -1), zj.expand(-1, zi.size(1), -1, -1), zi * zj]
        if self.n_pair_features:
            if pair_features is None:
                raise ValueError("this decoder was built with pair features; pass `pair_features`.")
            parts.append(pair_features)
        pair = torch.cat(parts, dim=-1)
        raw = self.net(pair).squeeze(-1)
        alive = node_mask > 0
        n = raw.size(-1)
        eye = torch.eye(n, device=raw.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = alive.unsqueeze(1) & alive.unsqueeze(2) & ~eye
        if prior is None:
            scores = F.softplus(raw) * pair_mask.float()
            row_sums = scores.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return scores / row_sums
        logits = torch.log(prior + self.prior_eps) + raw
        logits = logits.masked_fill(~pair_mask, float('-inf'))
        has_any = pair_mask.any(dim=-1, keepdim=True)
        probs = torch.softmax(logits.masked_fill(~has_any, 0.0), dim=-1)
        return probs * pair_mask.float()

def _row_normalize_te(te_matrix: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """Return the same directed weighted object used by graph_entropy: row-normalized TE."""
    te = np.asarray(te_matrix, dtype=float).copy()
    alive = np.asarray(node_mask) > 0
    te[~alive, :] = 0.0
    te[:, ~alive] = 0.0
    np.fill_diagonal(te, 0.0)
    row_sums = te.sum(axis=1, keepdims=True)
    out = np.zeros_like(te)
    valid = row_sums[:, 0] > 0
    out[valid] = te[valid] / row_sums[valid]
    return out


def chronological_split(n_samples: int, val_frac: float = 0.2, test_frac: float = 0.0, embargo: int = 0):
    """
    Chronological train / val / test split with an optional purge gap (`embargo`).

    The boundaries are placed exactly as before (so the calendar ranges don't move), but the
    first `embargo` samples of the val and test blocks are dropped. Without this gap the last
    training samples and the first validation samples are built from almost identical
    overlapping input windows. NetworkModel.train() sets embargo = L + label_horizon_steps by
    default (one full input window plus the label horizon).
    """
    embargo = max(0, int(embargo))
    n_test = int(n_samples * test_frac)
    n_val = int(n_samples * val_frac)
    n_train = n_samples - n_val - n_test
    train = list(range(0, n_train))
    val = list(range(min(n_train + embargo, n_train + n_val), n_train + n_val))
    test = list(range(min(n_train + n_val + embargo, n_samples), n_samples))
    return train, val, test


def walk_forward_split(n_samples: int, fold: int, n_folds: int, val_frac: float = 0.2, oos_frac: float = 0.5,
                       embargo: int = 0):
    """
    Expanding-window (walk-forward) split number `fold` of `n_folds` (0-based).

    The last `oos_frac` of the samples is cut into `n_folds` consecutive test blocks. For fold k the
    model is tested on block k, validated on the int(n_samples * val_frac) samples just before it and
    trained on EVERYTHING before the validation block, so the training block grows from fold to fold
    and nothing after a test block is ever used for it. The first `embargo` samples of each validation
    and test block are dropped (purge gap), exactly as in chronological_split. Pooled over the folds,
    the test blocks cover the last `oos_frac` of the sample (minus the purge gaps) without overlap.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in 0..{n_folds - 1} (got {fold})")
    embargo = max(0, int(embargo))
    oos_start = n_samples - int(n_samples * oos_frac)
    edges = np.linspace(oos_start, n_samples, n_folds + 1).round().astype(int)
    test_start, test_end = int(edges[fold]), int(edges[fold + 1])
    val_start = test_start - int(n_samples * val_frac)
    if val_start <= 0:
        raise ValueError(f"walk-forward fold {fold}: no training samples (val_frac={val_frac} + oos_frac={oos_frac} "
                         f"leave nothing before the first validation block). Lower one of them.")
    train = list(range(0, val_start))
    val = list(range(min(val_start + embargo, test_start), test_start))
    test = list(range(min(test_start + embargo, test_end), test_end))
    return train, val, test


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    if y_true.sum() == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 19)
    best_c, best_f1 = 0.5, -1.0
    for c in candidates:
        preds = (y_prob >= c).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0, sample_weight=sample_weight)
        if f1 > best_f1:
            best_f1, best_c = f1, c
    return float(best_c)


def evaluate(model: nn.Module, loader, device, threshold: Optional[float] = None,
            sample_weight: Optional[np.ndarray] = None):
    """
    sample_weight is optional and, if given, must align 1:1 with the loader's underlying subset
    order (shuffle=False). The pipeline no longer passes one: labels are per-step (intraday),
    so every window carries its own label and no reweighting is needed.
    """
    model.eval()
    all_probs, all_targets = [], []
    with torch.no_grad():
        for adjacency, features, masks, targets in loader:
            adjacency, features, masks = adjacency.to(device), features.to(device), masks.to(device)
            logits = model(adjacency, features, masks)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(targets.numpy())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)
    if not np.isfinite(y_prob).all():
        raise FloatingPointError(f"the TGNN predicted NaN for {int((~np.isfinite(y_prob)).sum())} of {len(y_prob)} "
                                 f"windows: its inputs or weights are not finite.")
    if sample_weight is not None:
        assert len(sample_weight) == len(y_true), \
            f"sample_weight length {len(sample_weight)} != loader length {len(y_true)}"
    if threshold is None:
        threshold = find_best_threshold(y_true, y_prob, sample_weight=sample_weight)
    y_pred = (y_prob >= threshold).astype(int)
    p = np.clip(y_prob, 1e-7, 1 - 1e-7)
    bce = float(np.average(-(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)), weights=sample_weight))
    return {'threshold': threshold, 'bce': bce,
            'precision': precision_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
            'recall': recall_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
            'f1': f1_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight),
            'auc': roc_auc_score(y_true, y_prob, sample_weight=sample_weight)
                  if len(np.unique(y_true)) > 1 else float('nan'),
            'n_positive': int(y_true.sum()), 'n_total': len(y_true)}, y_prob, y_true


def resolve_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def _subset_indices(loader) -> List[int]:
    """Dataset indices a (shuffle=False) loader iterates over, in order."""
    ds = loader.dataset
    if isinstance(ds, torch.utils.data.Subset):
        return list(ds.indices)
    return list(range(len(ds)))


def _row_kl(target: np.ndarray, pred: np.ndarray, valid_rows: np.ndarray, eps: float = 1e-6) -> float:
    """Mean over valid rows of KL(target_row || smoothed pred_row)."""
    if not valid_rows.any():
        return float('nan')
    t = target[valid_rows]
    q = pred[valid_rows] + eps
    q = q / q.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(t > 0, t * (np.log(t) - np.log(q)), 0.0)
    return float(terms.sum(axis=1).mean())


def _row_tv(target: np.ndarray, pred: np.ndarray, valid_rows: np.ndarray) -> float:
    """Mean over valid rows of total-variation distance 0.5 * sum |p - q| (in [0, 1])."""
    if not valid_rows.any():
        return float('nan')
    return float(0.5 * np.abs(target[valid_rows] - pred[valid_rows]).sum(axis=1).mean())


def _cosine_graph(node_states: np.ndarray, node_mask: np.ndarray) -> np.ndarray:
    """Unsupervised 'embedding graph': positive part of cosine similarity between alive nodes."""
    alive = node_mask > 0
    z = node_states / np.clip(np.linalg.norm(node_states, axis=1, keepdims=True), 1e-12, None)
    sim = np.clip(z @ z.T, 0.0, None)
    sim[~alive, :] = 0.0
    sim[:, ~alive] = 0.0
    np.fill_diagonal(sim, 0.0)
    return sim


def _graph_history(dataset: TemporalGraphDataset, batch_indices: Sequence[int]) -> torch.Tensor:
    """Observed TE graphs of each window, (b, L, n, n): snapshots i .. i + L - 1. The last one is the
    persistence forecast; the forecast head uses all of them (see TGNN._edge_history_features)."""
    return torch.stack([torch.stack([dataset.snapshots[i + k].te_graph for k in range(dataset.L)])
                        for i in batch_indices])


def _prev_graphs(dataset: TemporalGraphDataset, batch_indices: Sequence[int]) -> torch.Tensor:
    """TE graph of the last input snapshot (i + L - 1) for each sample index -- the persistence
    forecast and the prior used by graph_forecast_mode='residual'."""
    return torch.stack([dataset.snapshots[i + dataset.L - 1].te_graph for i in batch_indices])


def network_table_fingerprint(network_table: pd.DataFrame) -> str:
    """MD5 of the values, index and column names of the network table: the GLASSO and transfer-entropy caches are
    reused only for exactly the same data."""
    import hashlib
    h = hashlib.md5()
    h.update(pd.util.hash_pandas_object(network_table, index=True).to_numpy().tobytes())
    h.update(repr([str(c) for c in network_table.columns]).encode())
    return h.hexdigest()


class NetworkModel:
    def __init__(self, start_date: str, end_date: str):
        self.start_date = start_date
        self.end_date = end_date
        self._fitted_windows = {}
        self.tgnn_model: Optional[TGNN] = None
        self.tgnn_threshold: Optional[float] = None
        self.tgnn_dataset: Optional[TemporalGraphDataset] = None
        self.tgnn_val_metrics: Optional[dict] = None
        self.tgnn_test_metrics: Optional[dict] = None
        self.tgnn_train_loader = None
        self.tgnn_val_loader = None
        self.tgnn_test_loader = None
        self.tgnn_train_indices = None
        self.tgnn_val_indices = None
        self.tgnn_test_indices = None
        self.tgnn_train_sample_weight = None
        self.tgnn_val_sample_weight = None
        self.tgnn_test_sample_weight = None
        self.tgnn_embargo = 0
        self.tgnn_label_horizon_steps = 1
        self.entropy_top_k: Optional[int] = None
        self.entropy_norm: str = 'support'
        # which graph the PreCrash statistic takes the entropy of: 'forecast' = the model's G_hat_{t+1};
        # 'observed' = G_t, the graph observed at t (built from bars strictly before t)
        self.statistic_source: str = 'forecast'
        self.graph_settings: dict = {}
        self._feature_scale: Optional[Tuple[float, float]] = None
        self.tgnn_history: List[dict] = []
        self._dataset_timestamps = []
        self._crash_labels: Optional[pd.Series] = None
        self._H_normal_ref: Optional[float] = None
        self._H_normal_ref_values: Optional[np.ndarray] = None
        self._embedding_centroid: Optional[np.ndarray] = None
        self._dataset_parts = None      # (key, TE / partial-correlation snapshots) reused across train() calls
        # optional boolean Series on the label grid: an onset counts only from a CALM bar (see horizon_targets)
        self.onset_calm: Optional[pd.Series] = None

    def _entropy(self, graph: np.ndarray) -> float:
        """Graph entropy under this model's definition (see `entropy_top_k` in train())."""
        return graph_entropy(graph, top_k=self.entropy_top_k, normalise=self.entropy_norm)

    # ------------------------------------------------------------------------------------
    # Feature construction
    # ------------------------------------------------------------------------------------
    def _train_glasso_per_timestamp(self, rolling_network_table_corr: pd.DataFrame,
                                    cpu_count: int = 1) -> None:
        # Each GLASSO window only looks backward (rolling(..., closed='left')), so fitting
        # windows for every timestamp does not leak; chronological separation happens once,
        # in train(), via chronological_split() with a purge gap.
        training_date_range = rolling_network_table_corr.index.get_level_values(0).unique()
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

    @staticmethod
    def _te_matrix_for_timestamp(network_table: pd.DataFrame, timestamp: pd.Timestamp,
                                 lag: int = 1, lookback_periods: int = 240,
                                 n_bins: int = 5, n_surrogates: int = 0, edge_filter: str = 'quantile',
                                 fdr_q: float = 0.05, pvalue_method: str = 'empirical',
                                 surrogate_block: int = 1) -> Tuple[np.ndarray, List[str]]:
        """
        TE over the `lookback_periods` ROWS of network_table strictly before `timestamp`
        (same window length and same closed-left convention as the GLASSO features).
        """
        pos = network_table.index.searchsorted(timestamp, side='left')
        start = max(0, pos - lookback_periods)
        window_slice = network_table.iloc[start:pos]
        if len(window_slice) <= lag:
            raise ValueError(f"only {len(window_slice)} rows before {timestamp} (need > lag={lag})")
        alive_cols = window_slice.columns[window_slice.notna().all(axis=0)]
        if len(alive_cols) < 2:
            raise ValueError(f"fewer than 2 fully-observed columns in the TE window ending {timestamp}")
        te_df = transfer_entropy_matrix(window_slice.loc[:, alive_cols], lag=lag, n_bins=n_bins,
                                        n_surrogates=n_surrogates, edge_filter=edge_filter, fdr_q=fdr_q,
                                        pvalue_method=pvalue_method, surrogate_block=surrogate_block)
        return te_df.to_numpy(dtype=float), list(te_df.index)

    # ------------------------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------------------------
    def train(self, network_table: pd.DataFrame, crash_labels: pd.Series, intraday_period: int,
              L: int = 10, top_k_edges_per_node: int = 3, te_lag: int = 1, cpu_count: int = 1,
              val_frac: float = 0.2, test_frac: float = 0.15, batch_size: int = 32,
              n_epochs: int = 100, lr: float = 3e-3, weight_decay: float = 1e-4,
              patience: int = 20, seed: int = 42, graph_forecast_weight: float = 1.0,
              graph_forecast_warmup_epochs: int = 10, label_horizon_steps: int = 1,
              embargo: Optional[int] = None, graph_loss_type: str = 'kl',
              graph_forecast_mode: str = 'residual', shuffle_train: bool = True,
              glasso_cache_path: Optional[str] = None, entropy_top_k: Optional[int] = None,
              standardize_features: bool = True, selection_metric: str = 'graph',
              split=None, window_bars: Optional[int] = None, graph_freq: Optional[str] = None,
              te_surrogates: int = 0, te_edge_filter: str = 'quantile', te_fdr_q: float = 0.05,
              te_pvalue_method: str = 'empirical', te_cache_path: Optional[str] = None, te_surrogate_block: int = 1,
              tgnn_grid: Optional[List[dict]] = None, tgnn_seeds: int = 1,
              verbose: bool = True) -> None:
        """
        One-step-ahead task. A window's inputs are the L graphs G_{t-L+1}, ..., G_t; the model
        forecasts G_hat_{t+1} and the label is the crash flag C_{t+1} of the next step.

        crash_labels: INTRADAY 0/1 series on the same time grid as `network_table` (one flag
        per bar). The label of a window is the flag stamped at its target snapshot's timestamp
        (the step after its last input), shifted `label_horizon_steps - 1` bars further ahead.
        A daily series is rejected: it cannot define a one-step label.
        intraday_period: number of bars per day; only sets the feature lookback
        (L * intraday_period rows for the correlation / TE windows).
        label_horizon_steps: label horizon in steps (default 1 = the next bar). The graph
        forecast target is always the next step, so keep this at 1 for the PreCrash statistic.
        embargo: purge gap (in samples) dropped at the start of the val and test blocks. None ->
        L + label_horizon_steps, i.e. one full input window plus the label horizon, so no
        val/test sample shares an input snapshot with the preceding block.
        graph_loss_type: 'kl' (default; KL(target || forecast) per row of the row-stochastic
        TE graph) or 'mse'.
        graph_forecast_mode: 'residual' (default) or 'direct' -- see TGNN.
        glasso_cache_path: file in which the GLASSO fits (the slow step) are saved as soon as they
        finish and from which they are reloaded on the next run, provided the data are the same
        (same timestamps, columns and lookback). A failure later in the pipeline then no longer
        costs the GLASSO time. None disables it.
        entropy_top_k: keep only each node's top-k outgoing edges when computing graph entropy
        (statistic, benchmark, diagnostics and ablations alike); None = all edges.
        standardize_features: z-score the node features with the mean / std of the TRAINING block
        (partial correlations are small numbers, so without this the layer biases dominate and all
        nodes get near-identical embeddings).
        selection_metric: what picks the epoch that is kept and drives early stopping. 'graph'
        (default) = lowest validation graph-forecast loss, because the PreCrash statistic is built
        on the forecast; 'auc' = highest validation AUC of the classification head.
        window_bars: number of rows of `network_table` each graph (correlations and transfer entropy)
        is estimated on. None = L * intraday_period (ties the estimation window to the sequence
        length). Set it to estimate graphs on a SHORT window of FINE bars.
        graph_freq: spacing of the graphs (e.g. '1h') when `network_table` is on a finer grid (e.g.
        5-minute bars): one graph is built at every timestamp on that grid, from the `window_bars`
        fine bars strictly before it. `crash_labels` must then be on the graph grid, and a "step"
        everywhere in the pipeline (L, horizons, purge gap, benchmark window) is one graph.
        None = one graph per row of `network_table`.
        te_surrogates: > 0 builds the graphs from effective transfer entropy with a noise floor (see
        transfer_entropy_matrix_numpy): edges not distinguishable from shuffled data are removed.
        Graph entropy is then normalised by log(n - 1) (graph_entropy(normalise='size')).
        te_edge_filter / te_fdr_q / te_pvalue_method: which edges survive the noise floor -- each edge against
        the 95% quantile of its own shuffles ('quantile', the original rule), Benjamini-Hochberg across the
        edges of each graph at false-discovery rate te_fdr_q ('fdr'), or Bonferroni ('bonferroni'); see
        transfer_entropy_matrix_numpy.
        te_cache_path: file in which the transfer-entropy graphs are saved and reloaded, like the GLASSO fits.
        With many shuffles the graphs are the slow step; they do not depend on the crash labels, so runs that
        change only the labels (crash share, crash definition) reuse them. None disables it.
        split: optional callable (n_samples, embargo) -> (train_idx, val_idx, test_idx) that replaces
        the single chronological split (val_frac / test_frac are then ignored); used for walk-forward
        evaluation, see walk_forward_split. The blocks must be in time order: train, val, test.
        Calling train() again on the same data (another fold) reuses the GLASSO fits and the
        transfer-entropy graphs; only the model is refitted.
        shuffle_train: draw the training batches in a fresh random order every epoch (default).
        tgnn_grid: optional list of settings {'lr', 'gnn_hidden_dim', 'gru_hidden_dim', 'dropout',
        'graph_forecast_weight'} (missing keys keep the defaults): one network is trained per setting and the
        one with the best validation score (selection_metric) is kept. tgnn_seeds: the kept setting is trained
        with this many seeds and the networks are averaged (TGNNEnsemble: mean logit, mean graph forecast).
        Both use the training and validation blocks only. Defaults: one setting, one seed.
        Only the ORDER in which windows are shown to the optimiser changes: each window is still
        L consecutive graphs in time order, the model carries no state between windows, and the
        train / val / test split stays chronological. Without it every batch is a run of
        consecutive hours -- almost always a single class -- and the model chases the most
        recent stretch of the training block instead of fitting all of it. The stored loaders
        (tgnn_train_loader / val / test) are never shuffled; everything downstream relies on
        their time order.
        """
        if label_horizon_steps < 1:
            raise ValueError("label_horizon_steps must be >= 1 (a 0-step horizon is contemporaneous and leaks).")
        if selection_metric not in ('graph', 'auc'):
            raise ValueError(f"selection_metric must be 'graph' or 'auc' (got {selection_metric!r})")
        self.entropy_top_k = int(entropy_top_k) if entropy_top_k else None
        te_surrogates = int(te_surrogates or 0)
        self.entropy_norm = 'size' if te_surrogates > 0 else 'support'
        window_bars = int(window_bars) if window_bars else int(L * intraday_period)
        if te_edge_filter not in EDGE_FILTERS:
            raise ValueError(f"te_edge_filter must be one of {EDGE_FILTERS} (got {te_edge_filter!r})")
        self.graph_settings = {'window_bars': window_bars, 'graph_freq': graph_freq, 'te_surrogates': te_surrogates,
                               'entropy_norm': self.entropy_norm, 'te_edge_filter': te_edge_filter,
                               'te_fdr_q': float(te_fdr_q), 'te_pvalue_method': te_pvalue_method,
                               'te_lag': int(te_lag), 'te_surrogate_block': int(te_surrogate_block)}
        if graph_loss_type not in ('kl', 'mse'):
            raise ValueError(f"graph_loss_type must be 'kl' or 'mse' (got {graph_loss_type!r})")
        rolling_network_table_corr = rolling_correlations(network_table, window_bars, graph_freq)
        glasso_ts = rolling_network_table_corr.index.get_level_values(0).unique()
        if verbose:
            print(f"[NetworkModel.train] {len(glasso_ts)} graphs"
                  f"{'' if graph_freq is None else ' (one per ' + str(graph_freq) + ')'}, each estimated on the "
                  f"{window_bars} bars before it"
                  + (f"; transfer entropy keeps edges above the noise floor of {te_surrogates} shuffles"
                     + ("" if te_edge_filter == 'quantile' else
                        f" ({te_edge_filter} across the edges of each graph at {te_fdr_q:g}, {te_pvalue_method} "
                        f"p-values)")
                     if te_surrogates else ""))
        # the caches are keyed on the VALUES of the network table as well as its shape, so a change in any series
        # (e.g. a corrected SVIX) invalidates them instead of silently reusing fits of the old data
        data_fingerprint = network_table_fingerprint(network_table)
        cache_key = {'data': data_fingerprint, 'n_timestamps': int(len(glasso_ts)),
                     'first': str(glasso_ts[0]) if len(glasso_ts) else None,
                     'last': str(glasso_ts[-1]) if len(glasso_ts) else None,
                     'columns': [str(c) for c in network_table.columns], 'lookback_rows': int(window_bars)}
        if not self._fitted_windows and glasso_cache_path and os.path.exists(glasso_cache_path):
            with open(glasso_cache_path, 'rb') as fh:
                cached = pickle.load(fh)
            if cached.get('key') == cache_key:
                self._fitted_windows = {ts: types.SimpleNamespace(user_attrs=attrs)
                                        for ts, attrs in cached['fits'].items()}
                if verbose:
                    print(f"[NetworkModel.train] loaded {len(self._fitted_windows)} GLASSO fits from "
                          f"{glasso_cache_path} (same timestamps, columns and lookback) -- skipping the GLASSO step.")
            elif verbose:
                print(f"[NetworkModel.train] GLASSO cache {glasso_cache_path} was built on different data "
                      f"(timestamps, columns or lookback differ) -- refitting.")
        if not self._fitted_windows:
            if verbose:
                print("[NetworkModel.train] _fitted_windows is empty -- running "
                      "_train_glasso_per_timestamp first.")
            self._train_glasso_per_timestamp(rolling_network_table_corr=rolling_network_table_corr,
                                             cpu_count=cpu_count)
            if glasso_cache_path and self._fitted_windows:
                os.makedirs(os.path.dirname(os.path.abspath(glasso_cache_path)), exist_ok=True)
                with open(glasso_cache_path, 'wb') as fh:
                    pickle.dump({'key': cache_key,
                                 'fits': {ts: {'node_ids': list(study.user_attrs['node_ids']),
                                               'partial_corr': study.user_attrs['partial_corr']}
                                          for ts, study in self._fitted_windows.items()}}, fh)
                if verbose:
                    print(f"[NetworkModel.train] saved {len(self._fitted_windows)} GLASSO fits to {glasso_cache_path}")
        if not self._fitted_windows:
            raise RuntimeError("No GLASSO window produced a usable fit -- nothing to train on.")
        sample_ts = next(iter(self._fitted_windows.keys()))
        if sample_ts.tz is not None:
            if crash_labels.index.tz is None:
                crash_labels = crash_labels.tz_localize(sample_ts.tz)
            else:
                crash_labels = crash_labels.tz_convert(sample_ts.tz)
        elif crash_labels.index.tz is not None:
            crash_labels = crash_labels.tz_localize(None)

        crash_labels = crash_labels.sort_index()
        if not crash_labels.index.is_unique:
            raise ValueError("crash_labels has duplicate timestamps.")
        fitted_ts = pd.DatetimeIndex(sorted(self._fitted_windows.keys()))
        label_pos = crash_labels.index.get_indexer(fitted_ts)
        matched = float((label_pos >= 0).mean())
        if matched < 0.5:
            raise ValueError(
                f"crash_labels must be an INTRADAY series on the same time grid as network_table "
                f"(one 0/1 flag per bar): only {matched:.0%} of the {len(fitted_ts)} snapshot timestamps "
                f"have a label ({len(crash_labels)} labels, first index {crash_labels.index[0]}). "
                f"A daily crash series cannot define a one-step-ahead label.")
        label_values = crash_labels.to_numpy(dtype=float)

        te_matrices, pc_matrices, alive_node_ids, aligned_labels, used_timestamps = [], [], [], [], []
        skipped_no_te, skipped_too_few_nodes, skipped_no_label = 0, 0, 0
        skipped_bad_glasso, te_nonfinite = 0, 0
        first_te_error: Optional[Exception] = None
        parts_key = (int(L), int(window_bars), int(te_surrogates), te_edge_filter, float(te_fdr_q), te_pvalue_method,
                     int(label_horizon_steps), int(te_lag), int(te_surrogate_block), len(fitted_ts),
                     str(fitted_ts[0]), str(fitted_ts[-1]), tuple(network_table.shape),
                     hash(label_values.tobytes()), hash(label_pos.tobytes()))
        reuse_parts = self._dataset_parts is not None and self._dataset_parts[0] == parts_key
        if reuse_parts:
            (te_matrices, pc_matrices, alive_node_ids, aligned_labels, used_timestamps,
             skipped_no_te, skipped_too_few_nodes, skipped_no_label) = self._dataset_parts[1]
            if verbose:
                print("[NetworkModel.train] reusing the transfer-entropy graphs built by the previous train() call")

        # transfer-entropy graphs saved by an earlier run with the same data and graph settings
        te_cache_key = {'columns': [str(c) for c in network_table.columns], 'window_bars': int(window_bars),
                        'te_lag': int(te_lag), 'te_surrogates': int(te_surrogates), 'edge_filter': te_edge_filter,
                        'fdr_q': float(te_fdr_q), 'pvalue_method': te_pvalue_method,
                        'data': data_fingerprint,
                        'n_rows': int(network_table.shape[0]), 'first_row': str(network_table.index[0]),
                        'last_row': str(network_table.index[-1])}
        if int(te_surrogate_block) != 1:          # only when used, so caches built before this option stay valid
            te_cache_key['te_surrogate_block'] = int(te_surrogate_block)
        te_cache, te_cache_new = {}, 0
        if te_cache_path and not reuse_parts and os.path.exists(te_cache_path):
            with open(te_cache_path, 'rb') as fh:
                stored = pickle.load(fh)
            if stored.get('key') == te_cache_key:
                te_cache = stored['graphs']
                if verbose:
                    print(f"[NetworkModel.train] loaded {len(te_cache)} transfer-entropy graphs from {te_cache_path}")
            elif verbose:
                print(f"[NetworkModel.train] transfer-entropy cache {te_cache_path} was built with different data or "
                      f"graph settings -- recomputing.")
        if not reuse_parts:
            # compute the missing graphs in parallel (the slow step with many shuffles); errors are kept per timestamp
            # and handled in the loop below exactly as before
            todo = [ts for ts, pos in zip(fitted_ts, label_pos)
                    if ts not in te_cache and pos >= 0 and pos + label_horizon_steps - 1 < len(label_values)
                    and np.isfinite(label_values[pos + label_horizon_steps - 1])]
            if todo and cpu_count and cpu_count > 1:
                if verbose:
                    print(f"[NetworkModel.train] building {len(todo)} transfer-entropy graphs on {cpu_count} processes")
                built = Parallel(n_jobs=cpu_count, batch_size=max(1, len(todo) // (cpu_count * 20)))(
                    # each job gets only the rows its window uses, not the whole table
                    delayed(_te_graph_or_error)(
                        network_table.iloc[max(0, network_table.index.searchsorted(ts, side='left') - window_bars):
                                           network_table.index.searchsorted(ts, side='left')],
                        ts, te_lag, window_bars, te_surrogates, te_edge_filter, te_fdr_q, te_pvalue_method,
                        te_surrogate_block)
                    for ts in todo)
                for ts, result in zip(todo, built):
                    if not isinstance(result, Exception):
                        te_cache[ts] = result
                        te_cache_new += 1
        for timestamp, pos in ([] if reuse_parts else zip(fitted_ts, label_pos)):
            study = self._fitted_windows[timestamp]
            pc_node_ids = study.user_attrs['node_ids']
            pc_matrix = np.array(study.user_attrs['partial_corr'], dtype=float)
            # Label attached to this snapshot = crash flag stamped at its own timestamp, shifted
            # (label_horizon_steps - 1) bars ahead. A window's label is that of its TARGET
            # snapshot (i + L), i.e. label_horizon_steps bars after its last input.
            # Checked before the (expensive) TE step.
            label_at = pos + label_horizon_steps - 1
            if pos < 0 or label_at >= len(label_values) or not np.isfinite(label_values[label_at]):
                skipped_no_label += 1
                continue
            try:
                if timestamp in te_cache:
                    te_matrix_full, te_node_ids = te_cache[timestamp]
                else:
                    te_matrix_full, te_node_ids = \
                        NetworkModel._te_matrix_for_timestamp(network_table, timestamp, lag=te_lag,
                                                              lookback_periods=window_bars,
                                                              n_surrogates=te_surrogates, edge_filter=te_edge_filter,
                                                              fdr_q=te_fdr_q, pvalue_method=te_pvalue_method,
                                                              surrogate_block=te_surrogate_block)
                    te_cache[timestamp] = (te_matrix_full, te_node_ids)
                    te_cache_new += 1
            except (ValueError, np.linalg.LinAlgError) as exc:
                # Narrow on purpose: a programming error (NameError, TypeError, ...) must crash
                # loudly instead of being counted as "no TE data" for every timestamp.
                skipped_no_te += 1
                first_te_error = first_te_error or exc
                continue
            common_ids = sorted(set(pc_node_ids) & set(te_node_ids))
            if len(common_ids) < 2:
                skipped_too_few_nodes += 1
                continue
            if not np.isfinite(pc_matrix).all():
                # a GLASSO fit that did not converge (non-positive precision diagonal); fits cached by an earlier
                # version were not screened, so this is checked here as well
                skipped_bad_glasso += 1
                continue
            if not np.isfinite(te_matrix_full).all():
                te_nonfinite += 1                        # an undefined transfer entropy is no evidence of an edge
                te_matrix_full = np.nan_to_num(np.asarray(te_matrix_full, dtype=float), nan=0.0, posinf=0.0,
                                               neginf=0.0)
            pc_idx = [pc_node_ids.index(nid) for nid in common_ids]
            te_idx = [te_node_ids.index(nid) for nid in common_ids]
            te_matrices.append(te_matrix_full[np.ix_(te_idx, te_idx)])
            pc_matrices.append(pc_matrix[np.ix_(pc_idx, pc_idx)])
            alive_node_ids.append(common_ids)
            aligned_labels.append(float(label_values[label_at]))
            used_timestamps.append(timestamp)
        if te_cache_path and te_cache_new:
            os.makedirs(os.path.dirname(os.path.abspath(te_cache_path)), exist_ok=True)
            with open(te_cache_path, 'wb') as fh:
                pickle.dump({'key': te_cache_key, 'graphs': te_cache}, fh)
            if verbose:
                print(f"[NetworkModel.train] saved {len(te_cache)} transfer-entropy graphs to {te_cache_path}")
        self._dataset_parts = (parts_key, (te_matrices, pc_matrices, alive_node_ids, aligned_labels, used_timestamps,
                                           skipped_no_te, skipped_too_few_nodes, skipped_no_label))
        if verbose:
            print(f"[NetworkModel.train] built {len(used_timestamps)} usable timesteps "
                  f"(skipped: {skipped_no_te} no TE data, {skipped_too_few_nodes} <2 "
                  f"common alive nodes, {skipped_no_label} no label {label_horizon_steps} "
                  f"step(s) ahead, {skipped_bad_glasso} GLASSO fits with non-finite partial correlations)."
                  + (f" {te_nonfinite} transfer-entropy graphs had undefined entries, set to 0 (no edge)."
                     if te_nonfinite else ""))
        if skipped_bad_glasso > 0.1 * max(len(used_timestamps) + skipped_bad_glasso, 1):
            print(f"[NetworkModel.train] WARNING: {skipped_bad_glasso} GLASSO fits were unusable -- more than 10% of "
                  f"the timesteps. Check the series in the network (e.g. near-duplicate nodes).")
            if first_te_error is not None:
                print(f"[NetworkModel.train] first TE failure: {type(first_te_error).__name__}: {first_te_error}")
        if len(used_timestamps) <= L:
            raise RuntimeError(f"Only {len(used_timestamps)} usable timesteps (need > L={L}). "
                               f"First TE error: {first_te_error!r}")

        dataset = TemporalGraphDataset(te_matrices, pc_matrices, alive_node_ids, aligned_labels,
                                       L=L, top_k_edges_per_node=top_k_edges_per_node)
        if verbose:
            print(f"[NetworkModel.train] {len(dataset)} samples, "
                  f"{dataset.n_max_nodes} nodes in global vocabulary, L={L}")
            print(f"[NetworkModel.train] device: {DEVICE}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        train_order_rng = np.random.default_rng(seed)
        n_nodes = dataset.n_max_nodes
        if embargo is None:
            embargo = L + label_horizon_steps
        if split is not None:
            train_idx, val_idx, test_idx = (list(map(int, block)) for block in split(len(dataset), embargo))
            if train_idx and val_idx and not (max(train_idx) < min(val_idx)
                                              and (not test_idx or max(val_idx) < min(test_idx))):
                raise ValueError("split must return blocks in time order: train before val before test.")
        else:
            train_idx, val_idx, test_idx = chronological_split(len(dataset), val_frac, test_frac, embargo=embargo)
        if verbose:
            print(f"[NetworkModel.train] samples -- train: {len(train_idx)}, val: {len(val_idx)}, "
                  f"test: {len(test_idx)} (purge gap of {embargo} samples before val and test)")
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise RuntimeError(
                f"Empty train or validation split: {len(dataset)} samples give train={len(train_idx)}, "
                f"val={len(val_idx)}, test={len(test_idx)} after dropping a purge gap of {embargo} samples "
                f"(val_frac={val_frac}, test_frac={test_frac}). The validation block needs more than {embargo} "
                f"samples before purging. Samples come from {len(used_timestamps)} usable timesteps out of "
                f"{len(fitted_ts)} GLASSO fits ({len(glasso_ts)} timestamps had a correlation window); skipped: "
                f"{skipped_no_label} without a crash flag, {skipped_no_te} without TE data, "
                f"{skipped_too_few_nodes} with fewer than 2 common nodes. Use more data, or a smaller L.")
        if standardize_features:
            # Statistics from the snapshots the TRAINING windows use only (no look-ahead), alive nodes only.
            last_train_snapshot = train_idx[-1] + L
            vals = torch.cat([snap.node_features[snap.node_mask > 0].flatten()
                              for snap in dataset.snapshots[:last_train_snapshot + 1]])
            f_mean, f_std = float(vals.mean()), float(vals.std())
            f_std = f_std if f_std > 1e-12 else 1.0
            for snap in dataset.snapshots:
                snap.node_features = (snap.node_features - f_mean) / f_std * snap.node_mask.unsqueeze(-1)
            self._feature_scale = (f_mean, f_std)
        bad = [(name, i) for i, snap in enumerate(dataset.snapshots)
               for name, value in (('node features', snap.node_features), ('adjacency', snap.adjacency),
                                   ('TE graph', snap.te_graph)) if not torch.isfinite(value).all()]
        if bad:
            name, i = bad[0]
            raise ValueError(f"{len(bad)} non-finite TGNN inputs, the first in the {name} of the snapshot at "
                             f"{used_timestamps[i]}: the network would predict NaN. Delete the GLASSO / TE caches "
                             f"and rerun, or check the series of that window.")
            if verbose:
                print(f"[NetworkModel.train] node features standardised with training mean={f_mean:.4f}, "
                      f"std={f_std:.4f}")
        if verbose and self.entropy_top_k:
            print(f"[NetworkModel.train] graph entropy uses each node's top {self.entropy_top_k} outgoing edges")

        def make_loader(idx):
            return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, idx), batch_size=batch_size,
                                               shuffle=False, collate_fn=collate_graph_sequences)
        train_loader, val_loader = make_loader(train_idx), make_loader(val_idx)
        test_loader = make_loader(test_idx) if len(test_idx) > 0 else None

        base_cfg = {'lr': lr, 'gnn_hidden_dim': 32, 'gru_hidden_dim': 64, 'dropout': 0.1,
                    'graph_forecast_weight': graph_forecast_weight}

        def fit(cfg, run_seed, verbose=verbose):
            """One TGNN trained with settings `cfg` and seed `run_seed`: (model, best validation score, history)."""
            torch.manual_seed(run_seed)
            train_order_rng = np.random.default_rng(run_seed)
            lr = cfg['lr']
            graph_forecast_weight = cfg['graph_forecast_weight']
            model = TGNN(n_nodes=n_nodes, node_feature_dim=n_nodes, gnn_hidden_dim=int(cfg['gnn_hidden_dim']),
                         gru_hidden_dim=int(cfg['gru_hidden_dim']), dropout=float(cfg['dropout']),
                         graph_forecast_mode=graph_forecast_mode).to(DEVICE)
            train_labels = dataset.labels[train_idx]
            n_pos = float((train_labels == 1).sum())
            n_neg = float((train_labels == 0).sum())
            pos_weight = torch.tensor([n_neg / max(n_pos, 1e-8)], dtype=torch.float32, device=DEVICE)
            if verbose:
                print(f"[NetworkModel.train] train class balance -- positive: {n_pos:.0f}, "
                      f"negative: {n_neg:.0f}, pos_weight: {pos_weight.item():.2f}")
                print(f"[NetworkModel.train] one-step-ahead graph forecast ({graph_loss_type} loss); "
                      f"graph_forecast_weight={graph_forecast_weight:.3g} (warmed up linearly over "
                      f"the first {graph_forecast_warmup_epochs} epochs)")
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

            def graph_loss_fn(graph_forecast, target_graph, masks):
                target_mask = masks[:, -1] > 0
                valid_rows = (target_graph.sum(dim=-1) > 0) & target_mask
                if graph_loss_type == 'kl':
                    # Rows are probability vectors, so compare them as distributions.
                    # 0 * log(0) terms vanish because target_graph multiplies the log-ratio.
                    kl_rows = (target_graph * (torch.log(target_graph + 1e-8)
                                               - torch.log(graph_forecast + 1e-8))).sum(dim=-1)
                    return kl_rows[valid_rows].mean() if valid_rows.any() else kl_rows.sum() * 0.0
                valid = valid_rows.unsqueeze(-1) & target_mask.unsqueeze(1)
                graph_diff = (graph_forecast - target_graph) ** 2
                return graph_diff[valid].mean() if valid.any() else graph_diff.sum() * 0.0

            def validation_graph_losses():
                """(model, persistence) graph-forecast loss on the validation block."""
                model.eval()
                total, total_persist, cursor = 0.0, 0.0, 0
                with torch.no_grad():
                    for adjacency, features, masks, targets in val_loader:
                        idx = val_idx[cursor:cursor + targets.size(0)]
                        cursor += targets.size(0)
                        target_graph = torch.stack([dataset.snapshots[i + L].te_graph for i in idx]).to(DEVICE)
                        history = _graph_history(dataset, idx).to(DEVICE)
                        adjacency, features, masks = adjacency.to(DEVICE), features.to(DEVICE), masks.to(DEVICE)
                        forecast = model.forecast_graph(adjacency, features, masks, prev_graph=history)
                        total += graph_loss_fn(forecast, target_graph, masks).item() * len(idx)
                        total_persist += graph_loss_fn(history[:, -1], target_graph, masks).item() * len(idx)
                return total / max(len(val_idx), 1), total_persist / max(len(val_idx), 1)
            # Model selection: lowest validation graph-forecast loss (selection_metric='graph'), or highest
            # val AUC of the classification head ('auc'; falls back to -BCE if the block has one class).
            best_score, best_state, epochs_without_improvement = -np.inf, None, 0
            history_ = []
            for epoch in range(1, n_epochs + 1):
                model.train()
                warmup_frac = min(1.0, epoch / max(1, graph_forecast_warmup_epochs))
                current_graph_weight = graph_forecast_weight * warmup_frac
                total_cls_loss, total_graph_loss = 0.0, 0.0
                order = train_order_rng.permutation(len(train_idx)) if shuffle_train else np.arange(len(train_idx))
                for start in range(0, len(order), batch_size):
                    # The sample indices travel with the batch, so the target graph and the previous
                    # graph always belong to the windows in it, whatever the order.
                    batch_indices = [train_idx[j] for j in order[start:start + batch_size]]
                    adjacency, features, masks, targets = collate_graph_sequences([dataset[i] for i in batch_indices])
                    batch_n = targets.size(0)
                    target_graph = torch.stack([dataset.snapshots[i + L].te_graph for i in batch_indices]).to(DEVICE)
                    prev_graph = _graph_history(dataset, batch_indices).to(DEVICE)
                    adjacency, features, masks, targets = (adjacency.to(DEVICE), features.to(DEVICE),
                                                           masks.to(DEVICE), targets.to(DEVICE))
                    optimizer.zero_grad()
                    logits, graph_forecast = model(adjacency, features, masks, return_graph_forecast=True,
                                                   prev_graph=prev_graph)
                    cls_loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
                    graph_loss = graph_loss_fn(graph_forecast, target_graph, masks)
                    loss = cls_loss + current_graph_weight * graph_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"TGNN training diverged at epoch {epoch}: classification loss "
                                                 f"{cls_loss.item()}, graph loss {graph_loss.item()} (inputs are finite).")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_cls_loss += cls_loss.item() * batch_n
                    total_graph_loss += graph_loss.item() * batch_n
                train_cls = total_cls_loss / max(len(train_idx), 1)
                train_graph = total_graph_loss / max(len(train_idx), 1)
                val_metrics, _, _ = evaluate(model, val_loader, DEVICE)
                val_graph, val_graph_persist = validation_graph_losses()
                if selection_metric == 'graph':
                    score = -val_graph
                else:
                    score = val_metrics['auc'] if np.isfinite(val_metrics['auc']) else -val_metrics['bce']
                history_.append({'epoch': epoch, 'train_cls_loss': train_cls, 'train_graph_loss': train_graph,
                                          'val_auc': val_metrics['auc'], 'val_bce': val_metrics['bce'],
                                          'val_graph_loss': val_graph, 'val_graph_loss_persistence': val_graph_persist})
                if verbose and (epoch % 5 == 0 or epoch == 1):
                    print(f"[NetworkModel.train] epoch {epoch:0d} | cls_loss={train_cls:.4f} "
                          f"graph_loss={train_graph:.6g} (weight={current_graph_weight:.3g}) | "
                          f"val_graph_loss={val_graph:.6g} (persistence {val_graph_persist:.6g}) "
                          f"val_auc={val_metrics['auc']:.3f} val_bce={val_metrics['bce']:.4f}")
                if epoch < graph_forecast_warmup_epochs:
                    # Don't select (or count patience) before the graph head has trained at full
                    # weight: restoring an epoch-1 state returns an essentially untrained graph
                    # decoder, whose near-uniform forecasts make H(G_hat) -- and T -- constant.
                    continue
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        if verbose:
                            print(f"[NetworkModel.train] early stopping at epoch {epoch}")
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            return model, float(best_score), history_

        # Hyperparameters chosen on the validation block (tgnn_grid), then the chosen settings refitted with
        # tgnn_seeds seeds and the networks averaged (TGNNEnsemble). Defaults: one setting, one seed, as before.
        grid = [{**base_cfg, **c} for c in (tgnn_grid or [{}])]
        self.tgnn_tuning = []
        fits = []
        for g, cfg in enumerate(grid):
            m_, score_, hist_ = fit(cfg, seed, verbose=verbose and len(grid) == 1)
            self.tgnn_tuning.append({'config': {k: float(v) for k, v in cfg.items()}, 'val_score': score_,
                                     'epochs': len(hist_)})
            fits.append((score_, g, m_, hist_))
            if verbose and len(grid) > 1:
                print(f"[NetworkModel.train] TGNN setting {g + 1}/{len(grid)} {cfg}: validation "
                      f"{selection_metric} score {score_:.4f} after {len(hist_)} epochs")
        best_fit = max(fits, key=lambda x: (x[0], -x[1]))
        chosen = grid[best_fit[1]]
        members, self.tgnn_seed_scores = [best_fit[2]], [best_fit[0]]
        self.tgnn_history = best_fit[3]
        for s in range(1, max(1, int(tgnn_seeds))):
            m_, score_, _ = fit(chosen, seed + s, verbose=False)
            members.append(m_)
            self.tgnn_seed_scores.append(score_)
        self.tgnn_chosen_config = {k: float(v) for k, v in chosen.items()}
        if verbose and (len(grid) > 1 or len(members) > 1):
            print(f"[NetworkModel.train] TGNN: chosen setting {chosen}; {len(members)} seed(s), validation scores "
                  + ", ".join(f"{v:.4f}" for v in self.tgnn_seed_scores))
        model = members[0] if len(members) == 1 else TGNNEnsemble(members).to(DEVICE)
        final_val_metrics, _, _ = evaluate(model, val_loader, DEVICE)
        tuned_threshold = final_val_metrics['threshold']
        if verbose:
            print(f"\n[NetworkModel.train] final validation (C={tuned_threshold: .2f}): "
                  f"precision={final_val_metrics['precision']: .4f} "
                  f"recall={final_val_metrics['recall']: .4f} f1={final_val_metrics['f1']: .4f} "
                  f"auc={final_val_metrics['auc']: .4f}")
        test_metrics = None
        if test_loader is not None:
            test_metrics, _, _ = evaluate(model, test_loader, DEVICE, threshold=tuned_threshold)
            if verbose:
                print(f"[NetworkModel.train] held-out test (C={tuned_threshold: .4f}): "
                      f"precision={test_metrics['precision']: .4f} recall={test_metrics['recall']: .4f} "
                      f"f1={test_metrics['f1']: .4f} auc={test_metrics['auc']: .4f}")
        self.tgnn_model = model
        self.tgnn_threshold = tuned_threshold
        self.tgnn_dataset = dataset
        self.tgnn_val_metrics = final_val_metrics
        self.tgnn_test_metrics = test_metrics
        self.tgnn_train_loader = train_loader
        self.tgnn_val_loader = val_loader
        self.tgnn_test_loader = test_loader
        self.tgnn_train_sample_weight = self.tgnn_val_sample_weight = self.tgnn_test_sample_weight = None
        self.tgnn_train_indices = list(train_idx)
        self.tgnn_val_indices = list(val_idx)
        self.tgnn_test_indices = list(test_idx)
        self.tgnn_embargo = int(embargo)
        self.tgnn_label_horizon_steps = int(label_horizon_steps)
        self._dataset_timestamps = list(used_timestamps)
        self._crash_labels = crash_labels.copy()
        # References depend on the trained model -- invalidate any stale ones.
        self._H_normal_ref, self._H_normal_ref_values, self._embedding_centroid = None, None, None
        return None

    # ------------------------------------------------------------------------------------
    # Index helpers
    # ------------------------------------------------------------------------------------
    def sample_timestamps(self, loader, which: str = 'last_input') -> List[pd.Timestamp]:
        """
        Timestamp of each window in `loader` (shuffle=False), in loader order.
        which='last_input'  -> ts of the last input snapshot (i + L - 1). Its features use data
                               strictly before this timestamp, so this is the information cut-off.
        which='target'      -> ts of snapshot i + L (the graph-forecast target; with
                               label_horizon_steps=1 the label is the crash flag stamped at it).
        """
        if not self._dataset_timestamps:
            raise RuntimeError("call train() first")
        L = self.tgnn_dataset.L
        offset = L - 1 if which == 'last_input' else L
        return [self._dataset_timestamps[i + offset] for i in _subset_indices(loader)]

    def horizon_targets(self, loader, horizons_steps: Sequence[int] = (1,)) -> Dict[int, dict]:
        """
        Forward-looking targets on the INTRADAY label grid, aligned to `loader` order.

        For a window whose last input is step t (target snapshot at t + 1), horizon k gives
            y_k       = C_{t+k}, the crash flag k bars ahead (k = 1 is the bar stamped at the
                        target timestamp, i.e. the classification label when
                        label_horizon_steps = 1)
            eligible  = C_t == 0  (the last bar before the target was normal)
        so power at horizon k measures forecasting a crash ONSET k steps ahead from a normal
        state rather than recognising an ongoing crash. Bars are counted along the label series,
        so market closures are skipped, not counted. Entries outside the label series are NaN /
        not eligible.
        If `self.onset_calm` is set (a boolean Series observable at each bar, e.g. the scaled drawdown above
        -c * kappa), a window is eligible only if that bar was also calm: the onset must start from a market
        that is not already close to the crash threshold.
        """
        if self._crash_labels is None:
            raise RuntimeError("call train() first")
        values = self._crash_labels.to_numpy(dtype=float)
        pos = self._crash_labels.index.get_indexer(pd.DatetimeIndex(self.sample_timestamps(loader, which='target')))

        def flag_at(offset: int) -> np.ndarray:
            at = pos + offset
            ok = (pos >= 0) & (at >= 0) & (at < len(values))
            out = np.full(len(pos), np.nan)
            out[ok] = values[at[ok]]
            return out

        prev = flag_at(-1)
        calm = np.ones(len(pos), dtype=bool)
        if self.onset_calm is not None:
            flags = _align_series(self.onset_calm, self._crash_labels.index).fillna(False).to_numpy(dtype=bool)
            at = pos - 1
            ok = (pos >= 0) & (at >= 0) & (at < len(flags))
            calm = np.zeros(len(pos), dtype=bool)
            calm[ok] = flags[at[ok]]
        return {int(k): {'y': flag_at(int(k) - 1),
                         'eligible': (prev == 0) & calm & np.isfinite(flag_at(int(k) - 1))}
                for k in horizons_steps}

    def realised_entropy(self, loader, which: str = 'last_input') -> np.ndarray:
        """
        H of the REALISED TE graph per window of `loader` (shuffle=False).
        which='last_input' -> H(G_t): the persistence forecast's entropy (known at time t).
        which='target'     -> H(G_{t+1}): the oracle (not known at time t).
        """
        ds = self.tgnn_dataset
        offset = ds.L - 1 if which == 'last_input' else ds.L
        return np.array([self._entropy(ds.snapshots[i + offset].te_graph.numpy()) for i in _subset_indices(loader)])

    def te_network_statistics(self, loader, which: str = 'last_input') -> Dict[str, np.ndarray]:
        """
        Simple statistics of the REALISED effective transfer-entropy graph (before row normalisation) per window
        of `loader` (shuffle=False), the closer network competitors of the entropy statistic:
            te_density        share of the n(n - 1) possible directed edges that survive the noise floor
            te_total          total effective transfer entropy (sum of the edge weights, in nats)
            te_average        average weight of a surviving edge
            te_concentration  Herfindahl index of the nodes' out-strengths, sum_i (s_i / sum_j s_j)^2:
                              1 when one node sends all the flow, 1 / n when every node sends the same
            te_evenness       graph entropy with each node normalised by its own number of targets
                              (normalise='support'): the evenness part of the statistic without the density part
        A graph with no surviving edge gets 0 for every statistic (no flow), so no window is dropped.
        which='last_input' -> the graph at t, as for the statistic on the observed graph.
        """
        if self._dataset_parts is None:
            raise RuntimeError("call train() first")
        te_matrices = self._dataset_parts[1][0]
        offset = self.tgnn_dataset.L - 1 if which == 'last_input' else self.tgnn_dataset.L
        out = {name: [] for name in ('te_density', 'te_total', 'te_average', 'te_concentration', 'te_evenness')}
        for i in _subset_indices(loader):
            te = np.array(te_matrices[i + offset], dtype=float)
            np.fill_diagonal(te, 0.0)
            n = te.shape[0]
            n_edges = int((te > 0).sum())
            strength = te.sum(axis=1)
            total = float(strength.sum())
            out['te_density'].append(n_edges / max(n * (n - 1), 1))
            out['te_total'].append(total)
            out['te_average'].append(total / n_edges if n_edges else 0.0)
            out['te_concentration'].append(float(((strength / total) ** 2).sum()) if total > 0 else 0.0)
            # the entropy of the same graph normalised by each node's OWN number of targets: how evenly a node
            # spreads its flow over the edges it has, whatever their number (no edge: 0, as the other statistics)
            even = graph_entropy(te, top_k=self.entropy_top_k, normalise='support') if n_edges else 0.0
            out['te_evenness'].append(0.0 if not np.isfinite(even) else even)
        return {name: np.asarray(v, dtype=float) for name, v in out.items()}

    def lagged_network_statistics(self, loader, network_table: pd.DataFrame, which: str = 'last_input',
                                  q: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        Density and entropy of the two directed lagged-dependence graphs of lagged_dependence_graphs (lagged
        correlation and pairwise Granger causality), estimated on the SAME window as the transfer-entropy graph of
        each sample (the `window_bars` rows of `network_table` strictly before its timestamp, same lag) and with
        the same multiple-testing level (te_fdr_q). The entropy uses the same definition as the statistic
        (graph_entropy with this model's normalisation); a graph with no edge gets density 0 and entropy 0.
        Values are cached per timestamp, so the folds of a walk-forward run compute each window once.
        Returns {'lagcorr_density', 'lagcorr_entropy', 'granger_density', 'granger_entropy'}.
        """
        settings = self.graph_settings or {}
        window_bars = int(settings.get('window_bars') or 0)
        if not window_bars:
            raise RuntimeError("call train() first")
        q = float(settings.get('te_fdr_q', 0.05) if q is None else q)
        cache = self.__dict__.setdefault('_lagged_cache', {})
        names = ('lagcorr_density', 'lagcorr_entropy', 'granger_density', 'granger_entropy')
        out = {name: [] for name in names}
        index = network_table.index
        for ts in self.sample_timestamps(loader, which=which):
            key = (ts, window_bars, q)
            if key not in cache:
                pos = index.searchsorted(ts, side='left')
                window = network_table.iloc[max(0, pos - window_bars):pos]
                window = window.loc[:, window.notna().all(axis=0)].to_numpy(dtype=float)
                graphs = lagged_dependence_graphs(window, lag=1, q=q)
                row = {}
                for g_name in ('lagcorr', 'granger'):
                    g = graphs[g_name]
                    row[f'{g_name}_density'] = network_density(g)
                    h = self._entropy(g) if (g > 0).any() else 0.0
                    row[f'{g_name}_entropy'] = 0.0 if not np.isfinite(h) else float(h)
                cache[key] = row
            for name in names:
                out[name].append(cache[key][name])
        return {name: np.asarray(v, dtype=float) for name, v in out.items()}

    # ------------------------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------------------------
    def predict_mc_dropout(self, loader, n_samples: int = 30, mc_dropout_p: Optional[float] = None) -> dict:
        if self.tgnn_model is None:
            raise RuntimeError("No trained model available -- call .train() first.")
        original_ps = None
        if mc_dropout_p is not None:
            original_ps = [(m, m.p) for m in self.tgnn_model.modules() if isinstance(m, nn.Dropout)]
            self.tgnn_model.set_dropout_p(mc_dropout_p)
        try:
            results = mc_dropout_predict(self.tgnn_model, loader, DEVICE, n_samples=n_samples)
        finally:
            if original_ps is not None:
                for m, p in original_ps:
                    m.p = p
        if self.tgnn_threshold is not None:
            results['pred'] = (results['mean_prob'] >= self.tgnn_threshold).astype(int)
        return results

    def _forecast_entropy_passes(self, loader, n_samples: int = 30,
                                 mc_dropout_p: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """(n_samples, n_windows) array of H(G_hat_{t+1}) under MC dropout, plus labels."""
        if self.tgnn_model is None:
            raise RuntimeError("No trained model available -- call .train() first.")
        original_ps = None
        if mc_dropout_p is not None:
            original_ps = [(m, m.p) for m in self.tgnn_model.modules() if isinstance(m, nn.Dropout)]
            self.tgnn_model.set_dropout_p(mc_dropout_p)
        self.tgnn_model.eval()
        enable_dropout(self.tgnn_model)
        all_H, all_labels = [], None
        indices = _subset_indices(loader)
        try:
            with torch.no_grad():
                for _ in range(n_samples):
                    H_pass, labels_pass = [], []
                    cursor = 0
                    for adjacency, features, masks, targets in loader:
                        prev = _graph_history(self.tgnn_dataset, indices[cursor:cursor + len(targets)]).to(DEVICE)
                        cursor += len(targets)
                        adjacency, features, masks = adjacency.to(DEVICE), features.to(DEVICE), masks.to(DEVICE)
                        graph_forecast = self.tgnn_model.forecast_graph(adjacency, features, masks,
                                                                        prev_graph=prev).cpu().numpy()
                        H_pass.extend(self._entropy(g) for g in graph_forecast)
                        labels_pass.append(targets.numpy())
                    all_H.append(np.asarray(H_pass, dtype=float))
                    if all_labels is None:
                        all_labels = np.concatenate(labels_pass)
        finally:
            if original_ps is not None:
                for m, p in original_ps:
                    m.p = p
            self.tgnn_model.eval()
        return np.stack(all_H), all_labels

    def _statistic_entropy_passes(self, loader, n_samples: int = 30, mc_dropout_p: Optional[float] = None,
                                  source: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        (n_samples, n_windows) entropies the statistic is built on, plus labels. source (default:
        self.statistic_source): 'forecast' -> H(G_hat_{t+1}) per MC-dropout pass; 'observed' -> H(G_t),
        the entropy of the last observed graph, which involves no model and is identical in every pass.
        """
        source = source or self.statistic_source
        if source not in ('forecast', 'observed'):
            raise ValueError(f"statistic_source must be 'forecast' or 'observed' (got {source!r})")
        if source == 'forecast':
            return self._forecast_entropy_passes(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p)
        H = self.realised_entropy(loader, which='last_input')
        labels = np.concatenate([targets.numpy() for *_, targets in loader])
        return np.tile(H, (max(int(n_samples), 1), 1)), labels

    def fit_precrash_reference_graphs(self, network_table: Optional[pd.DataFrame] = None,
                                      reference_loader=None, n_samples: int = 30,
                                      mc_dropout_p: Optional[float] = None, verbose: bool = True) -> None:
        """
        Fit the normal benchmark H_bar^N = E[H(G_hat_{s+1}) | s normal] used by
        T_t = H(G_hat_{t+1}) - H_bar^N.

        H_bar^N is the MEAN OF ENTROPIES of the model's own forecasts -- computed exactly like
        the candidate -- over held-out windows whose label is normal (C_{s+1} = 0; default: the
        validation loader), so T has mean zero in the normal regime by construction. (The entropy
        of an AVERAGE graph would be biased upwards by the concavity of entropy, so the average of
        the entropies is used.) Validation windows are used (not training windows)
        because in-sample forecasts are unrealistically good.

        `network_table` is accepted for backward compatibility and ignored. The average
        realised normal training graph is still kept as `_te_normal_ref` for diagnostics.
        """
        if self.tgnn_dataset is None or self.tgnn_train_indices is None:
            raise RuntimeError("Call train() before fit_precrash_reference_graphs().")
        reference_loader = reference_loader or self.tgnn_val_loader
        H_passes, labels = self._statistic_entropy_passes(reference_loader, n_samples=n_samples,
                                                          mc_dropout_p=mc_dropout_p)
        H_mean = H_passes.mean(axis=0)
        normal = (labels == 0) & np.isfinite(H_mean)
        if normal.sum() == 0:
            raise RuntimeError("No normal windows with finite forecast entropy in the reference loader.")
        self._H_normal_ref_values = H_mean[normal]
        self._H_normal_ref = float(np.mean(self._H_normal_ref_values))

        # Diagnostic only: average realised normal training target graph.
        ds = self.tgnn_dataset
        n_max = ds.n_max_nodes
        te_sum, te_count, realised_H = np.zeros((n_max, n_max)), np.zeros((n_max, n_max)), []
        for idx in self.tgnn_train_indices:
            if ds.labels[idx + ds.L] != 0:
                continue
            snap = ds.snapshots[idx + ds.L]
            te, mask = snap.te_graph.numpy(), snap.node_mask.numpy() > 0
            pair = np.outer(mask, mask)
            te_sum[pair] += te[pair]
            te_count[pair] += 1.0
            realised_H.append(self._entropy(te))
        self._te_normal_ref = _row_normalize_te(te_sum / np.where(te_count > 0, te_count, 1.0),
                                                np.ones(n_max, dtype=np.float32))
        if verbose:
            print(f"[fit_precrash_reference_graphs] H^N = mean {self.statistic_source} entropy over {int(normal.sum())} "
                  f"normal reference windows = {self._H_normal_ref:.4f} "
                  f"(sd {np.std(self._H_normal_ref_values):.4f}); for comparison, mean realised "
                  f"normal training entropy = {np.nanmean(realised_H):.4f}, entropy of the averaged "
                  f"realised graph = {self._entropy(self._te_normal_ref):.4f}")

    def compute_precrash_statistic(self, loader, n_samples: int = 30,
                                   mc_dropout_p: Optional[float] = None, source: Optional[str] = None) -> dict:
        """
        One-step-ahead PreCrash statistic T_t = H(G_hat_{t+1}) - H_bar^N. For each history
        ending at t the TGNN forecasts G_hat_{t+1}; H(G_hat_{t+1}) is averaged over `n_samples`
        MC-dropout passes (`T_mc_mean` is the statistic, `T_per_pass` the individual passes).

        This returns the statistic only. The test -- reject H0 (normal regime) when
        T_t > F_0^{-1}(1 - alpha), F_0 = empirical distribution of T on held-out normal windows
        -- lives in StatisticalValidation.precrash_test.

        With statistic_source = 'observed' the statistic is T_t = H(G_t) - H_bar^N instead: the entropy
        of the graph observed at t (estimated on bars strictly before t), still tested against the crash
        state at t+1. `source` overrides self.statistic_source for this call (used to compare the two).
        """
        if self._H_normal_ref is None:
            raise RuntimeError("Call fit_precrash_reference_graphs() first.")
        H_passes, labels = self._statistic_entropy_passes(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p,
                                                          source=source)
        all_T = H_passes - self._H_normal_ref
        T_mc_mean = all_T.mean(axis=0)
        return {
            'T_per_pass': all_T,
            'T_mc_mean': T_mc_mean,
            'T_mc_std': all_T.std(axis=0),
            'H_candidate_mc_mean': H_passes.mean(axis=0),
            'labels': labels,
            'H_normal': self._H_normal_ref,
        }

    # ------------------------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------------------------
    def graph_forecast_diagnostics(self, loader, verbose: bool = True) -> dict:
        """
        Compare the graph-forecast head against two naive baselines on `loader`:
          persistence  : G_hat_{t+1} = G_t (the last input snapshot's TE graph)
          climatology  : G_hat_{t+1} = mean training target graph
        Metrics are averaged over alive rows: total-variation distance (0..1) and
        KL(target || forecast) with light smoothing. `skill_vs_persistence` = 1 - TV_model /
        TV_persistence (> 0 means the model beats persistence). Also reports how well each
        forecast's ENTROPY tracks the realised next-step entropy (Pearson r), which is what the
        PreCrash statistic actually uses.
        """
        ds, model = self.tgnn_dataset, self.tgnn_model
        L = ds.L
        clim_sum = np.zeros((ds.n_max_nodes, ds.n_max_nodes))
        for i in self.tgnn_train_indices:
            clim_sum += ds.snapshots[i + L].te_graph.numpy()
        clim = _row_normalize_te(clim_sum, np.ones(ds.n_max_nodes))
        rows = {k: [] for k in ('tv_model', 'tv_persist', 'tv_clim', 'kl_model', 'kl_persist', 'kl_clim',
                                'H_target', 'H_model', 'H_persist')}
        model.eval()
        indices = _subset_indices(loader)
        cursor = 0
        with torch.no_grad():
            for adjacency, features, masks, _ in loader:
                prev = _graph_history(ds, indices[cursor:cursor + adjacency.shape[0]]).to(DEVICE)
                forecast = model.forecast_graph(adjacency.to(DEVICE), features.to(DEVICE),
                                                masks.to(DEVICE), prev_graph=prev).cpu().numpy()
                for b in range(forecast.shape[0]):
                    i = indices[cursor]
                    cursor += 1
                    target = ds.snapshots[i + L].te_graph.numpy()
                    persist = ds.snapshots[i + L - 1].te_graph.numpy()
                    mask = masks[b, -1].numpy() > 0
                    valid = (target.sum(axis=1) > 0) & mask
                    clim_b = _row_normalize_te(clim, mask)
                    for name, pred in (('model', forecast[b]), ('persist', persist), ('clim', clim_b)):
                        rows[f'tv_{name}'].append(_row_tv(target, pred, valid))
                        rows[f'kl_{name}'].append(_row_kl(target, pred, valid))
                    rows['H_target'].append(self._entropy(target))
                    rows['H_model'].append(self._entropy(forecast[b]))
                    rows['H_persist'].append(self._entropy(persist))
        arr = {k: np.asarray(v, dtype=float) for k, v in rows.items()}

        def corr(a, b):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
                return float('nan')
            return float(np.corrcoef(a[ok], b[ok])[0, 1])

        out = {k: float(np.nanmean(arr[k])) for k in arr if k.startswith(('tv_', 'kl_'))}
        out['skill_vs_persistence'] = 1.0 - out['tv_model'] / out['tv_persist'] if out['tv_persist'] > 0 else float('nan')
        out['skill_vs_climatology'] = 1.0 - out['tv_model'] / out['tv_clim'] if out['tv_clim'] > 0 else float('nan')
        out['entropy_corr_model'] = corr(arr['H_model'], arr['H_target'])
        out['entropy_corr_persist'] = corr(arr['H_persist'], arr['H_target'])
        out['n_windows'] = len(indices)
        if verbose:
            print(f"[graph forecast] TV: model={out['tv_model']:.4f} persistence={out['tv_persist']:.4f} "
                  f"climatology={out['tv_clim']:.4f} | skill vs persistence={out['skill_vs_persistence']:+.3f} "
                  f"| corr(H_hat, H_true): model={out['entropy_corr_model']:.3f} "
                  f"persistence={out['entropy_corr_persist']:.3f}")
        return out

    def fit_embedding_reference(self, reference_loader=None) -> np.ndarray:
        """Centroid of the sequence embedding h_n over NORMAL windows of `reference_loader`
        (default: validation loader). Used only by the archived ablation ladder (legacy/AblationLadder.py)."""
        reference_loader = reference_loader or self.tgnn_val_loader
        self.tgnn_model.eval()
        embs, labels = [], []
        with torch.no_grad():
            for adjacency, features, masks, targets in reference_loader:
                h, _ = self.tgnn_model.encode(adjacency.to(DEVICE), features.to(DEVICE), masks.to(DEVICE))
                embs.append(h.cpu().numpy())
                labels.append(targets.numpy())
        embs, labels = np.concatenate(embs), np.concatenate(labels)
        if (labels == 0).sum() == 0:
            raise RuntimeError("No normal windows in the reference loader for the embedding centroid.")
        self._embedding_centroid = embs[labels == 0].mean(axis=0)
        return self._embedding_centroid

    def compute_ablation_statistics(self, loader, te_decoder=None, n_samples: int = 30,
                                    mc_dropout_p: Optional[float] = None) -> dict:
        """
        All six ablation-ladder statistics per window of `loader` (shuffle=False):
          H_true_te      entropy of the REALISED next-step TE graph (oracle; not a forecast)
          H_predicted_te MC-mean entropy of the TGNN graph forecast G_hat_{t+1}
          H_embedding    entropy of the unsupervised cosine-similarity graph of predicted node states
          P_precrash     MC-mean P(crash at the next step) from the classification head
          d_embedding    ||h_t - centroid of normal reference embeddings||
          T_precrash     H_predicted_te - H^N
        `te_decoder` is accepted for backward compatibility and ignored: the TGNN's own
        graph_decoder IS the trained TE decoder now.
        """
        if self._H_normal_ref is None:
            raise RuntimeError("Call fit_precrash_reference_graphs() first.")
        if self._embedding_centroid is None:
            self.fit_embedding_reference()
        ds = self.tgnn_dataset
        indices = _subset_indices(loader)
        pre = self.compute_precrash_statistic(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p)
        mc = self.predict_mc_dropout(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p)
        H_true = np.array([self._entropy(ds.snapshots[i + ds.L].te_graph.numpy()) for i in indices])
        H_emb, d_emb = [], []
        self.tgnn_model.eval()
        with torch.no_grad():
            for adjacency, features, masks, _ in loader:
                h, node_states = self.tgnn_model.encode(adjacency.to(DEVICE), features.to(DEVICE),
                                                        masks.to(DEVICE))
                h, node_states = h.cpu().numpy(), node_states.cpu().numpy()
                last_mask = masks[:, -1].numpy()
                for b in range(h.shape[0]):
                    H_emb.append(self._entropy(_cosine_graph(node_states[b], last_mask[b])))
                    d_emb.append(float(np.linalg.norm(h[b] - self._embedding_centroid)))
        return {'labels': pre['labels'],
                'H_true_te': H_true,
                'H_predicted_te': pre['H_candidate_mc_mean'],
                'H_embedding': np.asarray(H_emb, dtype=float),
                'P_precrash': mc['mean_prob'],
                'd_embedding': np.asarray(d_emb, dtype=float),
                'T_precrash': pre['T_mc_mean']}