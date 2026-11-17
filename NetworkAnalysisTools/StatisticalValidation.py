"""
StatisticalValidation.py

The PreCrash test and its validation.

Problem definition
------------------
At step t the model forecasts the next information-flow graph G_hat_{t+1} from the last L
graphs. With H the graph entropy,

    T_t      = H(G_hat_{t+1}) - H_bar^N,     H_bar^N = E[H(G_hat_{s+1}) | s normal]
    H0       : the state at t belongs to the normal regime, T_t ~ F_0  (E_{F_0}[T] = 0)
    H1       : T_t is stochastically larger than F_0
    decision : reject H0 at level alpha when T_t > F_0^{-1}(1 - alpha)

A step t is "normal" when no crash is flagged at the next step (C_{t+1} = 0). H_bar^N and F_0
are estimated on held-out normal windows: either once, on the validation block (fixed
benchmark), or on the normal windows among the R windows before t (rolling benchmark, which
absorbs slow drift in the entropy level) -- see normal_benchmark(). The test is applied to the
test block.

What is validated here (run_full_precrash_validation)
---------------------------------------------------
  1. Size              rejection rate on normal TEST windows vs. the nominal alpha
  2. Power             rejection rate on pre-crash windows, by horizon k (steps ahead),
                       restricted to windows whose last observed step was normal (onset)
  3. Forecast content  does G_hat_{t+1} beat persistence (G_hat_{t+1} = G_t), and does T beat
                       the same statistic built on the persistence forecast?
  5. Robustness        size and power across the inference settings (MC passes M, dropout p)
                       and across alpha; MC convergence of the statistic
  6. Dependence        size intervals use a moving-block bootstrap (consecutive windows
                       overlap); power intervals resample whole crash episodes
Check 4 (incremental value over the correlation spectral radius) is in
IncrementalPredictiveValue.py.

Calibration (calibration_curve, false_alarm_runs): the critical values are empirical quantiles of a
reference set of earlier normal windows, so validity is assessed empirically on held-out normal
windows -- uniform p-values, size equal to alpha on a fine grid of levels -- not derived from a
distributional assumption.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from NetworkAnalysisTools.DisplayNames import T_HTML
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score
import torch


# ======================================================================================
# Block bootstrap (serially dependent windows)
# ======================================================================================

def _block_resample(values: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap resample of a time-ordered 1D array (same length as input)."""
    n = len(values)
    block_len = int(np.clip(block_len, 1, n))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n]
    return values[idx]


def block_bootstrap_ci(values: np.ndarray, stat_fn, block_len: int, n_boot: int = 500,
                       ci: float = 0.95, seed: int = 0) -> Tuple[float, float]:
    """Percentile CI of stat_fn(values) under a moving-block bootstrap. Consecutive windows
    share almost all of their input data, so an i.i.d. bootstrap would understate the
    uncertainty; resampling contiguous blocks preserves that dependence."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    stats = np.array([stat_fn(_block_resample(values, block_len, rng)) for _ in range(n_boot)])
    lo, hi = np.nanquantile(stats, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def _default_block_len(network_model_obj) -> int:
    return max(1, int(getattr(network_model_obj, 'tgnn_embargo', 0) or getattr(network_model_obj.tgnn_dataset, 'L', 1)))


# ======================================================================================
# The test
# ======================================================================================

def critical_value(null_distribution: np.ndarray, alpha_level: float) -> float:
    """F_0^{-1}(1 - alpha)."""
    return float(np.nanquantile(np.asarray(null_distribution, dtype=float), 1 - alpha_level))


def empirical_pvalue(T: np.ndarray, null_distribution: np.ndarray) -> np.ndarray:
    """Upper-tail p-value of each T under F_0, with the +1 correction (never exactly 0)."""
    null = np.sort(np.asarray(null_distribution, dtype=float))
    null = null[np.isfinite(null)]
    T = np.asarray(T, dtype=float)
    n_ge = len(null) - np.searchsorted(null, T, side='left')
    p = (1.0 + n_ge) / (len(null) + 1.0)
    return np.where(np.isfinite(T), p, np.nan)


MIN_POOL = 30      # fewest normal windows a rolling benchmark may be built on


def post_crash_mask(labels: np.ndarray, exclusion: int) -> np.ndarray:
    """
    True for the windows that come within `exclusion` windows AFTER a crash window (label 1), in time order. Each
    flag only uses labels of EARLIER windows, so it is known when the window enters a reference set.
    """
    labels = np.asarray(labels)
    out = np.zeros(len(labels), dtype=bool)
    if exclusion <= 0 or not len(labels):
        return out
    crash = np.flatnonzero(labels == 1)
    for q in crash:
        out[q + 1:q + 1 + exclusion] = True
    return out & (labels != 1)


def normal_benchmark(H_ref: np.ndarray, labels_ref: np.ndarray, H_eval: np.ndarray, labels_eval: np.ndarray,
                     alpha_levels: Sequence[float], window: Optional[int] = None, exclusion: int = 0,
                     recovery: int = 24) -> dict:
    """
    The normal-regime benchmark of the test, for every evaluation window:

        centre_t  = H_bar^N_t                       mean entropy of the normal windows in the reference set N_t
        T_t       = H_t - centre_t                  the Crash statistic
        crit_t(a) = F_{0,t}^{-1}(1 - a)             upper a-quantile of (H - centre_t) over N_t
        p_t       = share of N_t with H >= H_t (with the +1 correction)

    window=None  (fixed benchmark): N_t is every normal window of the reference block, the same for all t --
                 H_bar^N and F_0 are estimated once.
    window=R     (rolling benchmark): N_t is the normal windows among the R windows immediately BEFORE t, taken
                 from the reference block followed by the evaluation block in time order. A window's label (the
                 crash state one step after its last input) is observed by the time the next window is
                 evaluated, so N_t uses nothing from t onwards. A window ENTERS N_t once it is older than t and
                 labelled normal, and LEAVES it once it is more than R windows old. A slow drift in the level of
                 entropy is absorbed by N_t instead of turning into false alarms. If fewer than MIN_POOL normal
                 windows fall in the last R, N_t is extended backwards until it has MIN_POOL.
    exclusion=E  normal windows that come within E windows after a crash window never enter N_t (they are normal
                 by label but the market is still recovering). 0 = no exclusion. The flag uses earlier labels only.
    recovery     length (in windows) of the post-crash period counted by the diagnostic `pool_post_crash`.

    H_ref / H_eval must be in time order, the reference block first.
    Returns arrays over the evaluation windows: 'T', 'centre', 'crit' ({alpha: array}), 'p_value', 'pool_size'
    (|N_t|), 'pool_span' (age in windows of the oldest member of N_t) and 'pool_post_crash' (share of N_t within
    `recovery` windows after a crash).
    """
    H_ref, H_eval = np.asarray(H_ref, dtype=float), np.asarray(H_eval, dtype=float)
    labels_ref, labels_eval = np.asarray(labels_ref), np.asarray(labels_eval)
    n_eval, n_ref = len(H_eval), len(H_ref)
    alphas = [float(a) for a in alpha_levels]
    centre, p_value = np.full(n_eval, np.nan), np.full(n_eval, np.nan)
    pool_size, pool_span, pool_post = np.zeros(n_eval, dtype=int), np.full(n_eval, np.nan), np.full(n_eval, np.nan)
    crit = {a: np.full(n_eval, np.nan) for a in alphas}
    H_all = np.r_[H_ref, H_eval]
    labels_all = np.r_[labels_ref, labels_eval]
    excluded = post_crash_mask(labels_all, int(exclusion))
    recovering = post_crash_mask(labels_all, int(recovery))
    normal_all = (labels_all == 0) & np.isfinite(H_all) & ~excluded
    if window is None:
        ref_idx = np.flatnonzero(normal_all[:n_ref])
        ref_pool = H_all[ref_idx]
        if len(ref_pool) < MIN_POOL:
            raise RuntimeError(f"Only {len(ref_pool)} normal windows in the reference block -- too few for a quantile.")
        centre[:] = ref_pool.mean()
        for a in alphas:
            crit[a][:] = np.quantile(ref_pool - ref_pool.mean(), 1 - a)
        p_value = empirical_pvalue(H_eval, ref_pool)
        pool_size[:] = len(ref_pool)
        pool_span[:] = n_ref + np.arange(n_eval) - ref_idx.min()
        pool_post[:] = recovering[ref_idx].mean()
    else:
        normal_positions = np.flatnonzero(normal_all)
        for j in range(n_eval):
            pos = n_ref + j
            pool_idx = normal_positions[(normal_positions >= pos - window) & (normal_positions < pos)]
            if len(pool_idx) < MIN_POOL:
                pool_idx = normal_positions[normal_positions < pos][-MIN_POOL:]
            if len(pool_idx) < MIN_POOL:
                continue                                           # not enough history yet: no test at t
            pool = H_all[pool_idx]
            centre[j], pool_size[j] = pool.mean(), len(pool)
            pool_span[j], pool_post[j] = pos - pool_idx.min(), recovering[pool_idx].mean()
            for a in alphas:
                crit[a][j] = np.quantile(pool, 1 - a) - centre[j]
            if np.isfinite(H_eval[j]):
                p_value[j] = (1.0 + np.sum(pool >= H_eval[j])) / (len(pool) + 1.0)
    return {'T': H_eval - centre, 'centre': centre, 'crit': crit, 'p_value': p_value, 'pool_size': pool_size,
            'pool_span': pool_span, 'pool_post_crash': pool_post}


def statistic_for_block(H: np.ndarray, labels: np.ndarray, H_before: np.ndarray, labels_before: np.ndarray,
                        window: Optional[int], fixed_centre: float, exclusion: int = 0) -> np.ndarray:
    """
    T for a block of windows OTHER than the evaluation block (e.g. the training / validation blocks
    used to fit the incremental-value models), centred the same way as the test statistic:
    fixed benchmark -> H - fixed_centre; rolling benchmark -> H minus the mean entropy of the normal
    windows among the `window` windows before each one (`H_before` = the windows preceding the block;
    the first windows without enough history get NaN).
    """
    H = np.asarray(H, dtype=float)
    if window is None:
        return H - fixed_centre
    return normal_benchmark(H_before, labels_before, H, labels, (), window=window, exclusion=exclusion)['T']


def _rejections(bench: dict) -> Dict[float, np.ndarray]:
    """Reject H0 at t iff T_t > crit_t(alpha). Windows without a benchmark never reject."""
    T = bench['T']
    return {a: np.where(np.isfinite(T) & np.isfinite(c), T > c, False) for a, c in bench['crit'].items()}


def _entropy_and_labels(network_model_obj, loader, n_samples: int, mc_dropout_p: Optional[float]):
    out = network_model_obj.compute_precrash_statistic(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p)
    return out['H_candidate_mc_mean'], out['labels'], out


def empirical_null_distribution(network_model_obj, normal_loader=None, n_samples: int = 30,
                                mc_dropout_p: Optional[float] = None) -> np.ndarray:
    """
    Sample from F_0 under the FIXED benchmark: H - mean(H) on REAL held-out windows whose label is
    normal (C_{t+1} = 0), with the given inference settings. Default loader: the validation loader.
    Used for the null diagnostics figure; the test itself goes through normal_benchmark().
    """
    normal_loader = normal_loader or network_model_obj.tgnn_val_loader
    H, labels, _ = _entropy_and_labels(network_model_obj, normal_loader, n_samples, mc_dropout_p)
    null_vals = H[(labels == 0) & np.isfinite(H)]
    return null_vals - null_vals.mean()


# ======================================================================================
# Check 1 -- Size
# ======================================================================================

def assess_size(bench: dict, labels: np.ndarray, block_len: int = 1, n_block_boot: int = 500,
                seed: int = 0) -> Dict[float, dict]:
    """
    Empirical size: rejection rate on NORMAL evaluation windows (label 0). The test is correctly
    sized when this is close to alpha; `alpha_in_ci` says whether alpha lies inside the
    block-bootstrap 95% interval. `critical_value` is the average critical value over those windows
    (it is constant under the fixed benchmark).
    """
    labels = np.asarray(labels)
    tested = np.isfinite(bench['T']) & np.isfinite(bench['centre'])
    normal = tested & (labels == 0)
    out = {}
    for a, reject in _rejections(bench).items():
        c = float(np.nanmean(bench['crit'][a][normal])) if normal.any() else float('nan')
        if normal.sum() < 2:
            out[a] = {'critical_value': c, 'n_normal': int(normal.sum()),
                      'warning': 'fewer than 2 normal windows in the evaluation block'}
            continue
        r = reject[normal].astype(float)
        ci = block_bootstrap_ci(r, np.mean, block_len, n_boot=n_block_boot, seed=seed)
        out[a] = {'critical_value': c, 'size': float(r.mean()), 'size_ci': ci,
                  'alpha_in_ci': bool(ci[0] <= a <= ci[1]), 'n_normal': int(normal.sum())}
    return out


# ======================================================================================
# Check 1b -- Calibration: is the test valid at every level, and how do false alarms arrive?
# ======================================================================================
# The critical values are empirical quantiles of a reference set of earlier normal windows, so there is no
# distributional result that guarantees level-alpha control: validity is ASSESSED, on held-out normal windows. A
# valid test has p-values that are uniform on normal windows, i.e. its rejection rate equals alpha at EVERY level,
# not only at the three reported ones. Normality of T plays no role.

CALIBRATION_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)


def calibration_curve(p_values: np.ndarray, labels: np.ndarray, grid: Sequence[float] = CALIBRATION_GRID,
                      block_len: int = 1, n_boot: int = 500, n_bins: int = 10, seed: int = 0) -> dict:
    """
    Calibration of the test on NORMAL evaluation windows (label 0 with a p-value):
      grid       per level a: empirical rejection rate P(p <= a) with its moving-block-bootstrap 95% interval
                 (consecutive windows overlap) and whether a lies inside it
      ks         Kolmogorov-Smirnov distance between the p-values and the uniform distribution (sup |F_n(u) - u|);
                 its usual p-value assumes independent draws and is NOT reported
      hist       counts of the p-values in `n_bins` equal bins of [0, 1] (each should hold n / n_bins)
    Rejecting when p <= a is the p-value form of the rule T > crit(a); the two differ only through the
    interpolation of the empirical quantile.
    """
    p, labels = np.asarray(p_values, dtype=float), np.asarray(labels)
    pn = p[(labels == 0) & np.isfinite(p)]
    out = {'n': int(len(pn)), 'grid': [], 'ks': float('nan'), 'hist': [], 'n_bins': int(n_bins)}
    if len(pn) < 2:
        return out
    for a in grid:
        r = (pn <= a).astype(float)
        ci = block_bootstrap_ci(r, np.mean, block_len, n_boot=n_boot, seed=seed)
        out['grid'].append({'alpha': float(a), 'size': float(r.mean()), 'ci': [float(ci[0]), float(ci[1])],
                            'alpha_in_ci': bool(ci[0] <= a <= ci[1])})
    srt = np.sort(pn)
    n = len(srt)
    out['ks'] = float(max(np.max(np.arange(1, n + 1) / n - srt), np.max(srt - np.arange(n) / n)))
    out['hist'] = np.histogram(pn, bins=n_bins, range=(0.0, 1.0))[0].astype(int).tolist()
    return out


def false_alarm_runs(reject: np.ndarray, labels: np.ndarray, steps_per_day: float = 24.0,
                     blocks: Optional[np.ndarray] = None) -> dict:
    """
    How false alarms ARRIVE on normal windows (label 0), in time order. Windows overlap, so rejections come in
    runs; what a user of the test experiences is the number of alarm runs, not the rejection rate.
      rate              share of normal windows rejected (the empirical size)
      alarms_per_day    rejected normal windows per day of normal windows
      runs              number of runs of consecutive rejected normal windows (a run never crosses a block)
      runs_per_week     runs per week of normal windows
      mean_run / max_run   length of the runs, in windows
    """
    reject, labels = np.asarray(reject, dtype=bool), np.asarray(labels)
    normal = labels == 0
    blocks = np.zeros(len(reject), dtype=int) if blocks is None else np.asarray(blocks)
    alarm = reject & normal
    lengths, current, n = [], 0, len(alarm)
    for i in range(n):
        if not alarm[i]:
            current = 0
            continue
        current += 1
        if i + 1 == n or not alarm[i + 1] or blocks[i + 1] != blocks[i]:
            lengths.append(current)
            current = 0
    n_normal = int(normal.sum())
    days = n_normal / steps_per_day if steps_per_day else float('nan')
    return {'n_normal': n_normal, 'rate': float(alarm.sum() / n_normal) if n_normal else float('nan'),
            'alarms_per_day': float(alarm.sum() / days) if days else float('nan'),
            'runs': int(len(lengths)), 'runs_per_week': float(len(lengths) / days * 7) if days else float('nan'),
            'mean_run': float(np.mean(lengths)) if lengths else 0.0, 'max_run': int(max(lengths)) if lengths else 0}


# ======================================================================================
# Check 2 -- Power by horizon
# ======================================================================================

def _episode_ids(indices: np.ndarray, max_gap: int) -> np.ndarray:
    """Cluster label per (sorted) window index: a new episode starts after a gap of more than max_gap."""
    if len(indices) == 0:
        return np.zeros(0, dtype=int)
    return np.r_[0, np.cumsum(np.diff(indices) > max_gap)]


def episode_bootstrap_ci(values: np.ndarray, episode: np.ndarray, n_boot: int = 1000, ci: float = 0.95,
                         seed: int = 0) -> Tuple[float, float]:
    """
    Percentile CI of mean(values) resampling whole crash EPISODES with replacement. The onset
    windows of one episode are consecutive hours of the same event, so they are resampled together;
    different episodes are far apart and treated as independent. (A moving-block bootstrap is
    degenerate here: with fewer onset windows than the block length every resample is the sample.)
    """
    ids = np.unique(episode)
    if len(ids) < 2:
        return float('nan'), float('nan')
    sums = np.array([values[episode == e].sum() for e in ids], dtype=float)
    counts = np.array([(episode == e).sum() for e in ids], dtype=float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    stats = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.quantile(stats, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def assess_power(bench: dict, horizon_targets: Dict[int, dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """
    Power of the test at forecasting a crash ONSET k steps ahead: rejection rate on windows with
    C_{t+k} = 1 among those whose last observed step was normal (C_t = 0) -- see
    NetworkModel.horizon_targets. Intervals resample crash episodes (episode_bootstrap_ci).
    Also reports, on the same eligible windows, the rejection rate when C_{t+k} = 0 and the
    (alpha-free) AUC of T.
    Returns {'by_alpha': {alpha: {k: {...}}}, 'auc': {k: auc}}.
    """
    T = bench['T']
    reject = _rejections(bench)
    by_alpha: Dict[float, dict] = {a: {} for a in reject}
    auc = {}
    for k, tgt in horizon_targets.items():
        eligible = tgt['eligible'] & np.isfinite(T)
        onset, quiet = eligible & (tgt['y'] == 1), eligible & (tgt['y'] == 0)
        auc[k] = float(roc_auc_score(np.r_[np.ones(onset.sum()), np.zeros(quiet.sum())], np.r_[T[onset], T[quiet]])) \
            if onset.sum() >= 1 and quiet.sum() >= 1 else float('nan')
        episode = _episode_ids(np.flatnonzero(onset), max_gap=int(k))
        n_episodes = int(len(np.unique(episode)))
        for a in reject:
            if onset.sum() < 2:
                by_alpha[a][k] = {'warning': f'insufficient pre-crash windows at horizon {k} (n={int(onset.sum())})'}
                continue
            r = reject[a][onset].astype(float)
            by_alpha[a][k] = {
                'power': float(r.mean()),
                'power_ci': episode_bootstrap_ci(r, episode, n_boot=n_boot, seed=seed),
                'false_positive_rate': float(reject[a][quiet].mean()) if quiet.any() else float('nan'),
                'n_pre_crash': int(onset.sum()), 'n_episodes': n_episodes, 'n_normal': int(quiet.sum()),
                'mean_T_pre_crash': float(T[onset].mean()),
                'mean_T_normal': float(T[quiet].mean()) if quiet.any() else float('nan')}
    return {'by_alpha': by_alpha, 'auc': auc}


# ======================================================================================
# Check 3 -- Forecast content
# ======================================================================================

def assess_forecast_content(network_model_obj, loader, normal_loader, T: np.ndarray,
                            horizon_targets: Dict[int, dict], alpha_levels: Sequence[float] = (0.01, 0.05, 0.1),
                            window: Optional[int] = None, seed: int = 0, verbose: bool = True,
                            n_samples: int = 30, mc_dropout_p: Optional[float] = None, exclusion: int = 0) -> dict:
    """
    Does the forecast add anything over the last observed graph?

    The statistic is compared with its counterpart built on the OTHER graph: if T uses the model
    forecast (statistic_source='forecast') the comparison is the persistence statistic H(G_t) - benchmark;
    if T uses the observed graph ('observed') the comparison is the forecast statistic
    H(G_hat_{t+1}) - benchmark. `comparison_source` says which; the keys named *persistence* hold the
    comparison in both cases (kept for backward compatibility).

    (a) Graph level: NetworkModel.graph_forecast_diagnostics -- total-variation skill of
        G_hat_{t+1} against persistence (G_t) and climatology.
    (b) Statistic level: T is compared with the SAME statistic built on the persistence forecast,
        T^pers_t = H(G_t) - benchmark, with the same (fixed or rolling) benchmark construction. If
        T^pers has the same power / AUC as T, the PreCrash statistic is effectively the entropy of
        the current graph.
    """
    graph = network_model_obj.graph_forecast_diagnostics(loader, verbose=verbose)
    ref_labels = np.concatenate([targets.numpy() for *_, targets in normal_loader])
    eval_labels = np.concatenate([targets.numpy() for *_, targets in loader])
    if getattr(network_model_obj, 'statistic_source', 'forecast') == 'observed':
        comparison = 'forecast'
        H_ref = network_model_obj._statistic_entropy_passes(normal_loader, n_samples, mc_dropout_p,
                                                            source='forecast')[0].mean(axis=0)
        H_eval = network_model_obj._statistic_entropy_passes(loader, n_samples, mc_dropout_p,
                                                             source='forecast')[0].mean(axis=0)
    else:
        comparison = 'persistence'
        H_ref = network_model_obj.realised_entropy(normal_loader, which='last_input')
        H_eval = network_model_obj.realised_entropy(loader, which='last_input')
    bench = normal_benchmark(H_ref, ref_labels, H_eval, eval_labels, alpha_levels, window=window, exclusion=exclusion)
    T_pers = bench['T']
    ok = np.isfinite(T) & np.isfinite(T_pers)
    corr = float(np.corrcoef(T[ok], T_pers[ok])[0, 1]) \
        if ok.sum() > 2 and np.std(T[ok]) > 0 and np.std(T_pers[ok]) > 0 else float('nan')
    return {'graph': graph, 'beats_persistence': bool(graph['skill_vs_persistence'] > 0),
            'persistence_statistic': assess_power(bench, horizon_targets, seed=seed),
            'corr_T_vs_persistence_statistic': corr, 'T_persistence': T_pers, 'comparison_source': comparison}


# ======================================================================================
# Check 5 -- Robustness to inference settings
# ======================================================================================

def assess_mc_convergence(network_model_obj, loader, M_values: Tuple[int, ...] = (5, 10, 20, 30, 50, 80),
                          n_repeats: int = 5, mc_dropout_p: Optional[float] = None, seed: int = 0) -> dict:
    """MC convergence: the spread of the mean forecast entropy across independent repeats should shrink as M grows."""
    results = {}
    for M in M_values:
        H_means = []
        for r in range(n_repeats):
            torch.manual_seed(seed + r)
            H, _, _ = _entropy_and_labels(network_model_obj, loader, M, mc_dropout_p)
            n_nan = int(np.isnan(H).sum())
            if n_nan > 0:
                print(f"  [M={M}, repeat={r}] WARNING: {n_nan}/{len(H)} windows produced NaN entropy "
                      f"(forecast graph with no positive outgoing flow)")
            H_means.append(float(np.nanmean(H)))
        results[M] = {'T_mean_across_repeats': float(np.nanmean(H_means) - network_model_obj._H_normal_ref),
                      'T_std_across_repeats': float(np.nanstd(H_means))}
    return results


def assess_robustness(network_model_obj, loader, normal_loader, horizon_targets: Dict[int, dict],
                      mc_dropout_p_grid: Tuple[Optional[float], ...] = (None, 0.1, 0.2, 0.3, 0.4),
                      n_samples_grid: Tuple[int, ...] = (15, 30, 50),
                      alpha_levels: Sequence[float] = (0.01, 0.05, 0.1), horizon: Optional[int] = None,
                      window: Optional[int] = None, exclusion: int = 0) -> List[dict]:
    """
    Re-runs the test under a grid of inference settings (dropout override p, number of MC
    passes M). At every cell the benchmark is RE-ESTIMATED with the same (p, M), so the statistic
    and its null always share their settings. Reports, per alpha, the size (normal evaluation
    windows) and the power at `horizon` (default: the shortest horizon in `horizon_targets`).
    """
    horizon = min(horizon_targets) if horizon is None else horizon
    tgt = horizon_targets[horizon]
    cells = []
    for p in mc_dropout_p_grid:
        for M in n_samples_grid:
            H_ref, labels_ref, _ = _entropy_and_labels(network_model_obj, normal_loader, M, p)
            H, labels, _ = _entropy_and_labels(network_model_obj, loader, M, p)
            bench = normal_benchmark(H_ref, labels_ref, H, labels, alpha_levels, window=window, exclusion=exclusion)
            T, reject = bench['T'], _rejections(bench)
            normal = np.isfinite(T) & (labels == 0)
            onset = tgt['eligible'] & (tgt['y'] == 1) & np.isfinite(T)
            by_alpha = {a: {'critical_value': float(np.nanmean(bench['crit'][a])),
                            'size': float(reject[a][normal].mean()) if normal.any() else float('nan'),
                            'power': float(reject[a][onset].mean()) if onset.any() else float('nan')}
                        for a in reject}
            cells.append({'mc_dropout_p': p, 'n_samples': M, 'horizon': int(horizon), 'mean_T': float(np.nanmean(T)),
                          'n_null': int(np.nanmean(bench['pool_size'])), 'by_alpha': by_alpha})
    return cells


# ======================================================================================
# MASTER ORCHESTRATION
# ======================================================================================

def run_full_precrash_validation(network_model_obj, loader, normal_loader=None,
                                 alpha_levels: Sequence[float] = (0.01, 0.05, 0.1),
                                 horizons_steps: Tuple[int, ...] = (1, 2, 3),
                                 n_samples: int = 30, mc_dropout_p: Optional[float] = None,
                                 benchmark_window: Optional[int] = None, benchmark_exclusion: int = 0,
                                 mc_dropout_p_grid: Tuple[Optional[float], ...] = (None, 0.1, 0.2, 0.3, 0.4),
                                 n_samples_grid: Tuple[int, ...] = (15, 30, 50),
                                 M_values: Tuple[int, ...] = (5, 10, 20, 30, 50, 80),
                                 block_len: Optional[int] = None, n_block_boot: int = 500,
                                 seed: int = 0, verbose: bool = True) -> dict:
    """
    Runs checks 1, 2, 3, 5 (and 6, through the bootstrap intervals) for the PreCrash test.
    Requires network_model_obj.fit_precrash_reference_graphs() with the same n_samples /
    mc_dropout_p.

    loader: evaluation windows (the test loader).
    normal_loader: held-out windows that precede them (default: the validation loader).
    benchmark_window: None = fixed benchmark (H_bar^N and F_0 estimated once on the normal windows
        of `normal_loader`); R = rolling benchmark over the R windows before each evaluation window
        (see normal_benchmark).
    benchmark_exclusion: normal windows within this many windows after a crash window never enter the reference
        set (see normal_benchmark); 0 = none.
    n_samples, mc_dropout_p: inference settings of the reported statistic.
    block_len: block length of the size bootstrap (default: the purge gap, i.e. L + label horizon).
        Power intervals resample crash episodes instead.
    """
    normal_loader = normal_loader or network_model_obj.tgnn_val_loader
    alpha_levels = tuple(float(a) for a in alpha_levels)
    block_len = int(block_len or _default_block_len(network_model_obj))
    report: dict = {'settings': {'alpha_levels': alpha_levels, 'horizons_steps': tuple(horizons_steps),
                                 'n_samples': n_samples, 'mc_dropout_p': mc_dropout_p, 'block_len': block_len,
                                 'n_block_boot': n_block_boot, 'benchmark_window': benchmark_window,
                                 'benchmark_exclusion': int(benchmark_exclusion),
                                 'entropy_top_k': getattr(network_model_obj, 'entropy_top_k', None),
                                 'statistic_source': getattr(network_model_obj, 'statistic_source', 'forecast')}}

    torch.manual_seed(seed)
    H_ref, labels_ref, _ = _entropy_and_labels(network_model_obj, normal_loader, n_samples, mc_dropout_p)
    H, labels, out = _entropy_and_labels(network_model_obj, loader, n_samples, mc_dropout_p)
    bench = normal_benchmark(H_ref, labels_ref, H, labels, alpha_levels, window=benchmark_window,
                             exclusion=benchmark_exclusion)
    T, reject = bench['T'], _rejections(bench)
    null = H_ref[(labels_ref == 0) & np.isfinite(H_ref)]
    null = null - null.mean()
    targets = network_model_obj.horizon_targets(loader, horizons_steps)
    statistic = dict(out)
    statistic.update({'T_mc_mean': T, 'T_per_pass': out['T_per_pass'] + out['H_normal'] - bench['centre'][None, :],
                      'H_normal': bench['centre']})
    report.update({'statistic': statistic, 'benchmark': bench, 'empirical_null': null,
                   'H_normal': float(np.nanmean(bench['centre'])), 'horizon_targets': targets,
                   'reference': {'H': H_ref, 'labels': labels_ref},
                   'tests': {a: {'alpha': a, 'critical_value': bench['crit'][a], 'reject': reject[a],
                                 'p_value': bench['p_value']} for a in alpha_levels}})
    if verbose:
        kind = 'fixed (validation block)' if benchmark_window is None else f'rolling, last {benchmark_window} windows'
        print(f"[benchmark] {kind}; pool of {int(np.nanmean(bench['pool_size']))} normal windows on average "
              f"(sd of H in the validation block {np.std(null):.5f}); evaluating {len(T)} windows "
              f"({int(np.sum(labels == 1))} pre-crash); block length {block_len}")
        print("[1/5] Size ...")
    report['size'] = assess_size(bench, labels, block_len, n_block_boot, seed)
    if verbose:
        print("[2/5] Power by horizon ...")
    report['power'] = assess_power(bench, targets, seed=seed)
    if report['settings']['statistic_source'] == 'observed':
        # the statistic is the entropy of the observed graph: no forecast, no MC dropout, nothing more to check
        return report
    if verbose:
        print("[3/5] Forecast content ...")
    report['forecast_content'] = assess_forecast_content(network_model_obj, loader, normal_loader, T, targets,
                                                         alpha_levels, benchmark_window, seed, verbose,
                                                         n_samples=n_samples, mc_dropout_p=mc_dropout_p,
                                                         exclusion=benchmark_exclusion)
    if verbose:
        print("[4/5] MC convergence ...")
    report['mc_convergence'] = assess_mc_convergence(network_model_obj, loader, M_values=M_values,
                                                     mc_dropout_p=mc_dropout_p, seed=seed)
    if verbose:
        print("[5/5] Robustness to inference settings ...")
    report['robustness'] = assess_robustness(network_model_obj, loader, normal_loader, targets,
                                             mc_dropout_p_grid=mc_dropout_p_grid, n_samples_grid=n_samples_grid,
                                             alpha_levels=alpha_levels, window=benchmark_window,
                                             exclusion=benchmark_exclusion)
    return report


def print_precrash_summary(report: dict) -> None:
    s = report['settings']
    print("\n" + "=" * 100 + "\nPRECRASH TEST -- VALIDATION SUMMARY\n" + "=" * 100)
    w = s.get('benchmark_window')
    print(f"T_t = H({'G_t' if s.get('statistic_source') == 'observed' else 'G_hat_t+1'}) - H_bar^N (mean H_bar^N = {report['H_normal']:.4f}); reject when T_t > F_0^-1(1 - alpha)\n"
          f"benchmark: {'fixed, normal validation windows' if w is None else f'rolling, normal windows among the previous {w}'}"
          f"; entropy on {'all edges' if not s.get('entropy_top_k') else 'the top ' + str(s['entropy_top_k']) + ' edges per node'}\n"
          f"(M={s['n_samples']}, dropout p={s['mc_dropout_p']}, block length={s['block_len']})")
    print("\n[1] SIZE -- rejection rate on normal test windows (block-bootstrap 95% CI):")
    for a, r in report['size'].items():
        if 'warning' in r:
            print(f"    alpha={a:<5g} {r['warning']}")
            continue
        print(f"    alpha={a:<5g} mean c_crit={r['critical_value']:+.5f}  size={r['size']:.3f} "
              f"[{r['size_ci'][0]:.3f}, {r['size_ci'][1]:.3f}]  n={r['n_normal']}  "
              f"[{'OK' if r['alpha_in_ci'] else 'FLAG: alpha outside CI'}]")
    print("\n[2] POWER -- crash onset k steps ahead, from a normal state (95% CI resampling crash episodes):")
    for a, by_k in report['power']['by_alpha'].items():
        for k, r in by_k.items():
            if 'warning' in r:
                print(f"    alpha={a:<5g} k={k}: {r['warning']}")
                continue
            print(f"    alpha={a:<5g} k={k}: power={r['power']:.3f} [{r['power_ci'][0]:.3f}, {r['power_ci'][1]:.3f}]  "
                  f"FPR={r['false_positive_rate']:.3f}  n_pre_crash={r['n_pre_crash']} in {r['n_episodes']} episodes  "
                  f"n_normal={r['n_normal']}")
    print("    AUC of T by horizon: " + ", ".join(f"k={k}: {v:.3f}" for k, v in report['power']['auc'].items()))
    if 'forecast_content' not in report:
        print("=" * 100)
        return
    fc = report['forecast_content']
    g = fc['graph']
    print(f"\n[3] FORECAST CONTENT -- TV distance to the realised graph: model={g['tv_model']:.4f}, "
          f"persistence={g['tv_persist']:.4f}, climatology={g['tv_clim']:.4f}; "
          f"skill vs persistence={g['skill_vs_persistence']:+.3f} (positive = better, 0 = no better)"
          f"{'' if fc['beats_persistence'] else ' [FLAG: does not beat persistence]'}")
    print(f"    corr(T, persistence statistic)={fc['corr_T_vs_persistence_statistic']:.3f}; AUC by horizon, "
          f"T vs persistence statistic: "
          + ", ".join(f"k={k}: {report['power']['auc'][k]:.3f} vs {v:.3f}"
                      for k, v in fc['persistence_statistic']['auc'].items()))
    print("\n[5] ROBUSTNESS -- MC convergence (sd of mean T across repeats):")
    for M, r in report['mc_convergence'].items():
        print(f"    M={M:<4d} sd={r['T_std_across_repeats']:.6f}")
    print("    size / power across inference settings (F_0 re-estimated per cell):")
    for cell in report['robustness']:
        print(f"    p={cell['mc_dropout_p']}, M={cell['n_samples']}: "
              + "  ".join(f"a={a:g}: {v['size']:.3f}/{v['power']:.3f}" for a, v in cell['by_alpha'].items()))
    print("=" * 100)


# ======================================================================================
# PLOTS
# ======================================================================================

_BLUE, _RED, _GREEN, _GREY = '#636EFA', '#EF553B', '#00CC96', '#7F7F7F'


def _err(values: Sequence[float], cis: Sequence[Tuple[float, float]]) -> dict:
    return dict(type='data', array=[ci[1] - v for v, ci in zip(values, cis)],
                arrayminus=[v - ci[0] for v, ci in zip(values, cis)])


def _robustness_matrix(cells: List[dict], alpha: float, key: str):
    p_vals = sorted({c['mc_dropout_p'] for c in cells}, key=lambda x: (x is not None, x or 0))
    m_vals = sorted({c['n_samples'] for c in cells})
    z = [[next(c['by_alpha'][alpha][key] for c in cells if c['mc_dropout_p'] == p and c['n_samples'] == m)
          for p in p_vals] for m in m_vals]
    return ['trained' if p is None else str(p) for p in p_vals], [str(m) for m in m_vals], z


def _style(fig: go.Figure) -> None:
    fig.update_xaxes(showline=True, linecolor='black', showgrid=False)
    fig.update_yaxes(showline=True, linecolor='black', showgrid=False)


def plot_all(report: dict, outdir: str = './figures') -> Dict[str, go.Figure]:
    """One PDF per check. outdir is resolved relative to the CALLER's cwd."""
    os.makedirs(outdir, exist_ok=True)
    figs = {}
    alphas = list(report['settings']['alpha_levels'])
    white = dict(paper_bgcolor='white', plot_bgcolor='white')

    ok = [a for a in alphas if 'size' in report['size'][a]]
    sizes = [report['size'][a]['size'] for a in ok]
    fig = go.Figure(go.Bar(x=[f'{a:g}' for a in ok], y=sizes, name='empirical size',
                           marker=dict(color=[_GREEN if report['size'][a]['alpha_in_ci'] else _RED for a in ok]),
                           error_y=_err(sizes, [report['size'][a]['size_ci'] for a in ok])))
    fig.add_trace(go.Scatter(x=[f'{a:g}' for a in ok], y=ok, mode='markers', name='nominal alpha',
                             marker=dict(color='black', symbol='line-ew-open', size=40, line=dict(width=2))))
    fig.update_layout(title='Empirical Size of ' + T_HTML + ' Across Nominal Significance Levels'
                            '<br><sup>Normal-regime test observations; 95% moving-block bootstrap intervals</sup>',
                      xaxis=dict(title='nominal alpha', type='category'), yaxis=dict(title='rejection rate'),
                      width=780, height=440, **white)
    _style(fig); fig.write_image(f'{outdir}/precrash_size.pdf'); figs['size'] = fig

    fig = go.Figure()
    for a in alphas:
        by_k = report['power']['by_alpha'][a]
        ks = [k for k, r in by_k.items() if 'warning' not in r]
        powers = [by_k[k]['power'] for k in ks]
        fig.add_trace(go.Bar(name=f'alpha={a:g}', x=[f't+{k}' for k in ks], y=powers,
                             error_y=_err(powers, [by_k[k]['power_ci'] for k in ks])))
    fig.update_layout(title='Empirical Power of ' + T_HTML + ' Across Forecast Horizons'
                            '<br><sup>Crash onsets k steps ahead from a normal state; 95% episode-bootstrap intervals</sup>',
                      barmode='group', xaxis=dict(title='horizon', type='category'),
                      yaxis=dict(title='power', range=[0, 1.05]), width=820, height=440, **white)
    _style(fig); fig.write_image(f'{outdir}/precrash_power.pdf'); figs['power'] = fig

    if 'forecast_content' not in report:
        print(f"[plot_all] saved {len(figs)} figures to {outdir}/")
        return figs
    fc = report['forecast_content']
    fig = make_subplots(rows=1, cols=2, subplot_titles=['Total-Variation Distance to the Realised Graph',
                                                        'Discriminatory Power Across Forecast Horizons'])
    fig.add_trace(go.Bar(x=['model', 'persistence', 'climatology'], showlegend=False,
                         y=[fc['graph'][k] for k in ('tv_model', 'tv_persist', 'tv_clim')],
                         marker=dict(color=[_BLUE, _GREY, _GREY])), row=1, col=1)
    ks = list(report['power']['auc'])
    fig.add_trace(go.Bar(name=T_HTML + ' (forecast)', x=[f't+{k}' for k in ks], y=[report['power']['auc'][k] for k in ks],
                         marker=dict(color=_BLUE)), row=1, col=2)
    fig.add_trace(go.Bar(name=T_HTML + ' (persistence)', x=[f't+{k}' for k in ks],
                         y=[fc['persistence_statistic']['auc'][k] for k in ks], marker=dict(color=_GREY)), row=1, col=2)
    fig.add_hline(y=0.5, line=dict(color='black', dash='dash'), row=1, col=2)
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    fig.update_xaxes(type='category', row=1, col=2)
    fig.update_layout(title='Predictive Content of the Graph Forecast Relative to the Persistence Benchmark', barmode='group',
                      width=950, height=420, **white)
    _style(fig); fig.write_image(f'{outdir}/precrash_forecast_content.pdf'); figs['forecast_content'] = fig

    Ms = list(report['mc_convergence'].keys())
    fig = go.Figure(go.Scatter(x=Ms, y=[report['mc_convergence'][M]['T_std_across_repeats'] for M in Ms],
                               mode='lines+markers', line=dict(color=_RED, width=2.5)))
    fig.update_layout(title='Monte Carlo Dropout Convergence of the Forecast-Based Statistic', xaxis=dict(title='M'),
                      width=720, height=420, **white)
    _style(fig); fig.write_image(f'{outdir}/precrash_mc_convergence.pdf'); figs['mc_convergence'] = fig

    a_mid = alphas[len(alphas) // 2]
    k_rob = report['robustness'][0]['horizon']
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f'Empirical Size (Nominal {a_mid:g})', f'Empirical Power at t+{k_rob}'],
                        horizontal_spacing=0.18)
    for c, key in enumerate(('size', 'power'), start=1):
        x, y, z = _robustness_matrix(report['robustness'], a_mid, key)
        fig.add_trace(go.Heatmap(z=z, x=x, y=y, colorscale='Blues', zmin=0, zmax=a_mid * 3 if key == 'size' else 1,
                                 text=[[f'{v:.2f}' for v in row] for row in z], texttemplate='%{text}',
                                 colorbar=dict(x=0.41 if c == 1 else 1.0, len=0.9)), row=1, col=c)
        fig.update_xaxes(title_text='MC dropout p', type='category', row=1, col=c)
        fig.update_yaxes(title_text='MC passes M', type='category', row=1, col=c)
    fig.update_layout(title=f'Sensitivity of Empirical Size and Power to Inference Settings (\u03b1 = {a_mid:g})'
                            '<br><sup>Benchmark re-estimated in every cell</sup>',
                      width=950, height=420, **white)
    fig.write_image(f'{outdir}/precrash_robustness.pdf'); figs['robustness'] = fig

    print(f"[plot_all] saved {len(figs)} figures to {outdir}/")
    return figs


def plot_full_validation_report(report: dict, outdir: str = './figures',
                                filename: str = 'precrash_full_validation_report.pdf') -> go.Figure:
    """
    Single combined figure "PreCrash Statistic -- Full Validation Report": one column per
    significance level; rows = Size, Power by horizon, Robustness (size), Robustness (power),
    then MC convergence spanning all columns (it does not depend on alpha).
    """
    os.makedirs(outdir, exist_ok=True)
    alphas = list(report['settings']['alpha_levels'])
    n = len(alphas)
    k_rob = report['robustness'][0]['horizon']
    col_titles = [f'α={a:g}' for a in alphas]
    row_labels = ['Size', 'Power', f'Robustness: size', f'Robustness: power (t+{k_rob})', 'MC convergence']
    per = lambda: [{} for _ in range(n)]
    fig = make_subplots(rows=5, cols=n, specs=[per(), per(), per(), per(), [{'colspan': n}] + [None] * (n - 1)],
                        subplot_titles=col_titles * 4 + [''], vertical_spacing=0.075, horizontal_spacing=0.08)
    for c, a in enumerate(alphas, start=1):
        s = report['size'][a]
        if 'size' in s:
            fig.add_trace(go.Bar(x=['normal windows'], y=[s['size']], error_y=_err([s['size']], [s['size_ci']]),
                                 marker=dict(color=_GREEN if s['alpha_in_ci'] else _RED)), row=1, col=c)
        fig.add_hline(y=a, line=dict(color='black', dash='dash'), row=1, col=c)

        by_k = report['power']['by_alpha'][a]
        ks = [k for k, r in by_k.items() if 'warning' not in r]
        powers = [by_k[k]['power'] for k in ks]
        fig.add_trace(go.Bar(x=[f't+{k}' for k in ks], y=powers, marker=dict(color=_BLUE),
                             error_y=_err(powers, [by_k[k]['power_ci'] for k in ks])), row=2, col=c)
        fig.add_hline(y=a, line=dict(color='black', dash='dash'), row=2, col=c)
        fig.update_yaxes(range=[0, 1.05], row=2, col=c)
        fig.update_xaxes(type='category', row=2, col=c)

        for row, key in ((3, 'size'), (4, 'power')):
            x, y, z = _robustness_matrix(report['robustness'], a, key)
            fig.add_trace(go.Heatmap(z=z, x=x, y=y, zmin=0, zmax=1, coloraxis='coloraxis',
                                     text=[[f'{v:.2f}' for v in r] for r in z], texttemplate='%{text}',
                                     textfont=dict(size=9)), row=row, col=c)
            fig.update_xaxes(type='category', row=row, col=c)
            fig.update_yaxes(type='category', row=row, col=c)

    Ms = list(report['mc_convergence'].keys())
    fig.add_trace(go.Scatter(x=Ms, y=[report['mc_convergence'][M]['T_std_across_repeats'] for M in Ms],
                             mode='lines+markers', line=dict(color=_RED, width=2)), row=5, col=1)
    fig.update_xaxes(title_text='MC passes M', row=5, col=1)
    fig.update_yaxes(title_text='sd of mean ' + T_HTML, row=5, col=1)

    mid = (n + 1) // 2
    fig.update_yaxes(title_text='rejection rate', row=1, col=1)
    fig.update_yaxes(title_text='power', row=2, col=1)
    fig.update_xaxes(title_text='horizon (steps ahead)', row=2, col=mid)
    for row in (3, 4):
        fig.update_yaxes(title_text='MC passes M', row=row, col=1)
        fig.update_xaxes(title_text='MC dropout p', row=row, col=mid)
    for row, label in enumerate(row_labels, start=1):
        lo, hi = fig.get_subplot(row, 1).yaxis.domain
        fig.add_annotation(text=label, xref='paper', yref='paper', x=1.0, xanchor='left',
                           y=(lo + hi) / 2, yanchor='middle', textangle=90, showarrow=False)
    _style(fig)
    fig.update_layout(title='Validation Summary of ' + T_HTML, showlegend=False,
                      width=max(560, 300 * n + 80), height=1500, paper_bgcolor='white', plot_bgcolor='white',
                      margin=dict(r=70, b=130),
                      coloraxis=dict(colorscale='Blues', cmin=0, cmax=1,
                                     colorbar=dict(title='rejection rate', orientation='h', len=0.5, thickness=12,
                                                   x=0.5, xanchor='center', y=-0.06, yanchor='top')))
    path = os.path.join(outdir, filename)
    fig.write_image(path)
    print(f"[plot_full_validation_report] saved {path}")
    return fig


def plot_null_diagnostics(report: dict, outdir: str = './figures', null_distribution: Optional[np.ndarray] = None,
                          filename: str = 'precrash_null_diagnostics.pdf') -> go.Figure:
    """
    The statistic under H0 and the calibration of the test, from the NORMAL evaluation windows:
      left    empirical CDF of T with the pooled critical values (dotted)
      middle  histogram of the p-values (a valid test gives a flat histogram; dashed line = uniform)
      right   empirical size against the nominal level on a fine grid of levels with 95% moving-block-bootstrap
              intervals (a valid test lies on the diagonal)
    The middle and right panels need report['calibration'] (calibration_curve) or, failing that,
    report['benchmark']['p_value'] and report['statistic']['labels']; without p-values only the left panel is drawn.
    Normality of T is not checked: the critical values are empirical quantiles, so it plays no role in validity.
    """
    os.makedirs(outdir, exist_ok=True)
    T = np.sort(np.asarray(report['empirical_null'] if null_distribution is None else null_distribution, dtype=float))
    T = T[np.isfinite(T)]
    n = len(T)
    if n < 3:
        raise ValueError(f"plot_null_diagnostics needs at least 3 finite null values, got {n}")
    cal = report.get('calibration')
    if cal is None and report.get('benchmark') is not None and report.get('statistic') is not None:
        cal = calibration_curve(report['benchmark']['p_value'], report['statistic']['labels'],
                                block_len=int(report.get('settings', {}).get('block_len') or 1), n_boot=200)
    has_cal = bool(cal and cal.get('grid'))
    n_cols = 3 if has_cal else 1
    titles = ['Empirical CDF of \U0001d4af under H<sub>0</sub>'] + (
        ['Distribution of p-values under H<sub>0</sub>', 'Empirical against nominal size'] if has_cal else [])
    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=titles, horizontal_spacing=0.09)
    fig.add_trace(go.Scatter(x=T, y=np.arange(1, n + 1) / n, mode='lines', line=dict(color=_BLUE, width=2.5)),
                  row=1, col=1)
    for a in report.get('settings', {}).get('alpha_levels', ()):
        fig.add_vline(x=critical_value(T, a), line=dict(color='black', dash='dot', width=1),
                      annotation=dict(text=f'α={a:g}', font=dict(size=10)), row=1, col=1)
    fig.update_xaxes(title_text='\U0001d4af (normal windows)', row=1, col=1)
    fig.update_yaxes(title_text='F(\U0001d4af)', range=[0, 1.02], row=1, col=1)
    if has_cal:
        counts, n_bins = cal['hist'], cal['n_bins']
        width = 1.0 / n_bins
        fig.add_trace(go.Bar(x=[(i + 0.5) * width for i in range(n_bins)], y=counts, width=width * 0.95,
                             marker=dict(color=_BLUE, opacity=0.75)), row=1, col=2)
        fig.add_hline(y=cal['n'] / n_bins, line=dict(color='black', dash='dash', width=1.5), row=1, col=2)
        fig.update_xaxes(title_text='p-value', range=[0, 1], row=1, col=2)
        fig.update_yaxes(title_text='windows', row=1, col=2)
        g = cal['grid']
        x, y = [r['alpha'] for r in g], [r['size'] for r in g]
        top = max([r['ci'][1] for r in g] + x) * 1.08
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode='lines', line=dict(color='black', dash='dash', width=1.5)),
                      row=1, col=3)
        fig.add_trace(go.Scatter(x=x, y=y, mode='markers+lines', line=dict(color=_RED, width=2),
                                 marker=dict(size=7, color=[_RED if not r['alpha_in_ci'] else _GREEN for r in g]),
                                 error_y=_err(y, [tuple(r['ci']) for r in g])), row=1, col=3)
        fig.update_xaxes(title_text='nominal level', range=[0, top], row=1, col=3)
        fig.update_yaxes(title_text='rejection rate', range=[0, top], row=1, col=3)
    fig.update_xaxes(showline=True, linecolor='black', showgrid=False, zeroline=False)
    fig.update_yaxes(showline=True, linecolor='black', showgrid=False, zeroline=False)
    sub = (f"<br><sup>{cal['n']} normal windows; Kolmogorov-Smirnov distance of the p-values from uniform "
           f"{cal['ks']:.3f}; green: nominal level inside the 95% interval</sup>") if has_cal else ''
    fig.update_layout(title='Empirical Null Distribution and Calibration of ' + T_HTML + sub,
                      showlegend=False, width=1300 if has_cal else 700, height=520,
                      paper_bgcolor='white', plot_bgcolor='white', margin=dict(t=110))
    path = os.path.join(outdir, filename)
    fig.write_image(path)
    print(f"[plot_null_diagnostics] saved {path}")
    return fig
