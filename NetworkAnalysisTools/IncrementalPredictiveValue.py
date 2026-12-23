"""
IncrementalPredictiveValue.py

Analysis 4: Incremental predictive value / forecast encompassing.

Companion to StatisticalValidation.py (size, power and calibration of the Crash test). This
module asks the forecast-encompassing question:

    Does the PreCrash statistic (H_t := T_t) contain predictive information about an UPCOMING crash that a
    conventional global network statistic -- the correlation spectral radius (rho_t) --
    does not already capture?

Define the forward-looking crash indicator Y_{t+k} = C_{t+k}, the crash flag k steps (bars of
the intraday grid) after the window's last input (see NetworkModel.horizon_targets; k = 1 is
the classification label). Fit three logistic models per horizon, all restricted to windows
whose last observed step was normal (so this measures forecasting an ONSET, not recognising
an ongoing crash):

    Model 1 (rho only):      Pr(Y_{t+h}=1) = F(a_rho + b_rho * rho_t)
    Model 2 (H only):        Pr(Y_{t+h}=1) = F(a_H   + b_H   * H_t)
    Model 3 (combined):      Pr(Y_{t+h}=1) = F(a + b_H*H_t + b_rho*rho_t [+ g'Z_t])

Z_t (optional): network-level controls -- density, total edge weight -- passed via the
`Z` dict, so that an entropy "advantage" isn't just spectral radius's own confound (rho
can mechanically rise just because the network gets denser / edges get heavier).

The interesting test is NOT whether b_H is significant in Model 3 in-sample -- it's
whether Model 3 (or rho+controls+H) beats Model 1 (rho [+controls]) OUT-OF-SAMPLE, via:
    H0: entropy provides no incremental predictive information conditional on rho (+Z)
    H1: entropy DOES provide incremental predictive information conditional on rho (+Z)
tested via a paired MOVING-BLOCK bootstrap over the held-out test set (see
_bootstrap_auc_brier_diff; consecutive windows share most of their input data, so an i.i.d.
bootstrap would overstate significance)
comparing out-of-sample AUC and Brier score, rather than an in-sample coefficient p-value.

Two helpers below produce the two input series (H, rho) aligned to the SAME per-window
time index the rest of the pipeline uses:
  - H_t: already produced elsewhere -- pass network_model_obj.compute_precrash_statistic(
    loader, ...)['T_mc_mean'] (and ['labels']) directly. Not recomputed here.
  - rho_t: NOT previously computed at this granularity anywhere in the pipeline -- eda.py
    computes correlation spectral radius per-DAY and resamples to WEEKLY for plotting,
    which is a different time index than the loader's per-window (t-L,...,t) snapshots.
    compute_spectral_radius_per_window() below recomputes it fresh, per-window, at each
    window's LAST INPUT timestamp (network_model_obj.sample_timestamps), using only data
    strictly before it -- the same information set the TGNN sees -- so H, rho, and labels
    come out row-aligned by construction.
  - Z_t (optional): compute_network_controls_per_window() reads density / total edge
    weight directly off the loader's adjacency batches, in the loader's own iteration
    order -- REQUIRES the loader to have shuffle=False (same assumption already relied on
    by compute_precrash_statistic's labels/T_mc_mean alignment).
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from NetworkAnalysisTools.DisplayNames import T_HTML, RHO_HTML
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ======================================================================================
# Alignment helpers -- produce rho_t / Z_t on the same per-window index as H_t / labels
# ======================================================================================

def _spectral_radius_for_window(window_df: pd.DataFrame, correlation: bool = True) -> float:
    if window_df.shape[0] < 2 or window_df.shape[1] < 2:
        return float('nan')
    values = window_df.to_numpy(dtype=float)
    finite_cols = np.all(np.isfinite(values), axis=0)
    values = values[:, finite_cols]
    if values.shape[1] < 2:
        return float('nan')
    centered = values - values.mean(axis=0, keepdims=True)
    if correlation:
        std = centered.std(axis=0, keepdims=True)
        std[std == 0] = 1.0
        centered = centered / std
    cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    return float(eigvals[-1])


def compute_spectral_radius_per_window(network_model_obj, loader, network_table: pd.DataFrame,
                                       lookback: pd.Timedelta = pd.Timedelta(days=1),
                                       correlation: bool = True) -> np.ndarray:
    """
    rho_t, one value per window in `loader`, in the SAME order compute_precrash_statistic()
    returns labels/T_mc_mean in.

    Each value is computed at the window's last input (network_model_obj.sample_timestamps), on
    the `lookback` of data strictly before it (closed-left), the convention of the TE and GLASSO
    features, so rho uses the same information set as the statistic.

    `loader` must have shuffle=False (see module docstring).
    """
    timestamps = network_model_obj.sample_timestamps(loader, which='last_input')
    idx = network_table.index
    values = []
    for ts in timestamps:
        window_df = network_table.loc[(idx >= ts - lookback) & (idx < ts), :]
        values.append(_spectral_radius_for_window(window_df, correlation=correlation))
    return np.asarray(values, dtype=float)


def compute_network_controls_per_window(loader) -> Dict[str, np.ndarray]:
    """
    Z_t controls -- density and total edge weight -- read directly off the loader's
    adjacency batches (last snapshot of each window, matching the "current state" used
    everywhere else in this pipeline). Iterates the loader itself, so it's aligned to
    labels/T_mc_mean by construction PROVIDED `loader` has shuffle=False.

    Note: self-loops (the identity added in build_adjacency_from_te) are excluded, and the
    adjacency rows are normalised, so total edge weight measures the share of off-diagonal
    flow rather than a raw TE magnitude.
    """
    density_vals, edge_weight_vals = [], []
    for adjacency, features, masks, targets in loader:
        adj_last = adjacency[:, -1].cpu().numpy()   # (batch, n, n)
        mask_last = masks[:, -1].cpu().numpy()      # (batch, n)
        for b in range(adj_last.shape[0]):
            alive = mask_last[b] > 0
            n_alive = int(alive.sum())
            sub = adj_last[b][np.ix_(alive, alive)].copy()
            np.fill_diagonal(sub, 0.0)
            possible_edges = max(n_alive * (n_alive - 1), 1)
            density_vals.append(float((sub > 0).sum()) / possible_edges)
            edge_weight_vals.append(float(sub.sum()))
    return {'density': np.asarray(density_vals, dtype=float),
            'total_edge_weight': np.asarray(edge_weight_vals, dtype=float)}


# ======================================================================================
# Core hypothesis test
# ======================================================================================

def _fit_logreg(X: np.ndarray, y: np.ndarray) -> Optional[LogisticRegression]:
    if len(np.unique(y)) < 2:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))
    clf.fit(X, y)
    return clf


def _eval(clf, X: np.ndarray, y: np.ndarray) -> dict:
    if clf is None or len(np.unique(y)) < 2:
        return {'auc': float('nan'), 'brier': float('nan'), 'prob': None}
    prob = clf.predict_proba(X)[:, 1]
    return {'auc': float(roc_auc_score(y, prob)), 'brier': float(brier_score_loss(y, prob)), 'prob': prob}


def _bootstrap_auc_brier_diff(y_test: np.ndarray, prob_baseline: np.ndarray, prob_challenger: np.ndarray,
                              n_bootstrap: int = 1000, seed: int = 0, block_len: int = 1) -> dict:
    """
    Paired moving-block bootstrap over the (time-ordered) held-out test rows. Models are
    fixed; only which test rows are scored varies. block_len=1 reduces to the i.i.d. bootstrap.

    H0: challenger provides no improvement over baseline. One-sided p-values: fraction of
    bootstrap replicates where the challenger's improvement is <= 0.
    """
    rng = np.random.default_rng(seed)
    n = len(y_test)
    block_len = int(np.clip(block_len, 1, n))
    n_blocks = int(np.ceil(n / block_len))
    auc_deltas, brier_deltas = [], []
    for _ in range(n_bootstrap):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n]
        y_b = y_test[idx]
        if len(np.unique(y_b)) < 2:
            continue
        auc_deltas.append(roc_auc_score(y_b, prob_challenger[idx]) - roc_auc_score(y_b, prob_baseline[idx]))
        brier_deltas.append(brier_score_loss(y_b, prob_baseline[idx]) - brier_score_loss(y_b, prob_challenger[idx]))
    auc_deltas, brier_deltas = np.asarray(auc_deltas), np.asarray(brier_deltas)
    return {
        'mean_delta_auc': float(auc_deltas.mean()) if len(auc_deltas) else float('nan'),
        'p_value_auc': float((auc_deltas <= 0).mean()) if len(auc_deltas) else float('nan'),
        'mean_delta_brier': float(brier_deltas.mean()) if len(brier_deltas) else float('nan'),
        'p_value_brier': float((brier_deltas <= 0).mean()) if len(brier_deltas) else float('nan'),
        'n_bootstrap_used': int(len(auc_deltas)),
        'block_len': block_len,
    }


def _design(block: dict):
    """(T, rho, {control: array}, row mask of finite inputs) for one block of windows."""
    T, rho = np.asarray(block['T'], dtype=float), np.asarray(block['rho'], dtype=float)
    Z = {k: np.asarray(v, dtype=float) for k, v in (block.get('Z') or {}).items()}
    valid = np.isfinite(T) & np.isfinite(rho)
    for v in Z.values():
        valid &= np.isfinite(v)
    return T, rho, Z, valid


NETWORK_CONTROLS = ('density', 'total_edge_weight')
STATE_CONTROLS = ('scaled_drawdown',)          # the variable the crash state is defined from
VOLATILITY_CONTROL = 'realised_volatility'     # plain market volatility, a competitor of the network statistics
FORECAST_CONTROL = 'tgnn_probability'          # log-odds of the crash probability predicted by the TGNN
# Competitors of T: each is tested alone, with T, and in both "added to" directions; none is ever a control.
# {name in Z: (design key, label)}. The TGNN keeps its original design keys ('fc', 'H_plus_fc').
# The te_* statistics are simple summaries of the same effective transfer-entropy graph as T
# (NetworkModel.te_network_statistics): they ask whether the ENTROPY of the graph matters, or any summary would do.
# The lagcorr_* / granger_* statistics are the density and entropy of directed lagged-correlation and pairwise
# Granger-causality graphs on the same windows (NetworkModel.lagged_network_statistics): they ask whether TRANSFER
# ENTROPY matters, or any directed lagged graph would do. te_evenness is the entropy normalised by each node's own
# number of edges, i.e. the statistic without its density part.
COMPETITORS = {FORECAST_CONTROL: ('fc', 'TGNN'),
               'te_density': ('te_density', 'TE density'),
               'te_total': ('te_total', 'total TE'),
               'te_average': ('te_average', 'average TE'),
               'te_concentration': ('te_concentration', 'TE concentration'),
               'te_evenness': ('te_evenness', 'TE evenness'),
               'lagcorr_density': ('lagcorr_density', 'lagged-correlation density'),
               'lagcorr_entropy': ('lagcorr_entropy', 'lagged-correlation entropy'),
               'granger_density': ('granger_density', 'Granger density'),
               'granger_entropy': ('granger_entropy', 'Granger entropy')}
TE_SUMMARIES = ('TE density', 'total TE', 'average TE', 'TE concentration')
OTHER_NETWORKS = ('TE evenness', 'lagged-correlation density', 'lagged-correlation entropy', 'Granger density',
                  'Granger entropy')
NETWORK_COMPETITORS = tuple(label for key, (_, label) in COMPETITORS.items() if key != FORECAST_CONTROL)
# The seven models built from the statistic T, the spectral radius rho and the market's current drawdown
# (each alone, every pair, all three), and three with the market's realised volatility (alone, with T, with rho).
# Keys are the design names used in the report dictionaries; a model is absent when its inputs were not supplied.
MODEL_LABELS = {'H': 'T', 'rho': 'rho', 'state': 'drawdown', 'vol': 'volatility', 'combined': 'T + rho',
                'H_plus_state': 'T + drawdown', 'rho_plus_state': 'rho + drawdown',
                'combined_plus_state': 'T + rho + drawdown', 'H_plus_vol': 'T + volatility',
                'rho_plus_vol': 'rho + volatility', 'fc': 'TGNN', 'H_plus_fc': 'T + TGNN',
                **{design: label for key, (design, label) in COMPETITORS.items() if key != FORECAST_CONTROL},
                **{f'H_plus_{design}': f'T + {label}' for key, (design, label) in COMPETITORS.items()
                   if key != FORECAST_CONTROL}}
# (variable added, what the model already contains, baseline design, challenger design)
INCREMENTS = [('T', 'rho', 'rho', 'combined'), ('T', 'drawdown', 'state', 'H_plus_state'),
              ('T', 'rho + drawdown', 'rho_plus_state', 'combined_plus_state'),
              ('rho', 'T', 'H', 'combined'), ('rho', 'drawdown', 'state', 'rho_plus_state'),
              ('rho', 'T + drawdown', 'H_plus_state', 'combined_plus_state'),
              ('drawdown', 'T', 'H', 'H_plus_state'), ('drawdown', 'rho', 'rho', 'rho_plus_state'),
              ('drawdown', 'T + rho', 'combined', 'combined_plus_state'),
              ('T', 'volatility', 'vol', 'H_plus_vol'), ('rho', 'volatility', 'vol', 'rho_plus_vol'),
              ('volatility', 'T', 'H', 'H_plus_vol'), ('volatility', 'rho', 'rho', 'rho_plus_vol'),
              ('T', 'TGNN', 'fc', 'H_plus_fc'), ('TGNN', 'T', 'H', 'H_plus_fc')] + \
             [inc for key, (design, label) in COMPETITORS.items() if key != FORECAST_CONTROL
              for inc in (('T', label, design, f'H_plus_{design}'), (label, 'T', 'H', f'H_plus_{design}'))]


def adjust_pvalues(p_values: Sequence[Optional[float]], method: str = 'holm') -> list:
    """
    Multiplicity-adjusted p-values of a family of tests, in the input order (None / NaN entries are left out of
    the family and returned as None). 'holm': Holm step-down (family-wise error rate); 'bh': Benjamini-Hochberg
    (false-discovery rate). Adjusted values are capped at 1.
    """
    p = np.array([np.nan if v is None else float(v) for v in p_values], dtype=float)
    ok = np.flatnonzero(np.isfinite(p))
    out = [None] * len(p)
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind='stable')]
    ranked = p[order]
    if method == 'holm':
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == 'bh':
        adj = np.minimum.accumulate((m / np.arange(1, m + 1) * ranked)[::-1])[::-1]
    else:
        raise ValueError(f"method must be 'holm' or 'bh' (got {method!r})")
    for idx, value in zip(order, np.minimum(adj, 1.0)):
        out[int(idx)] = float(value)
    return out


def run_incremental_value_analysis(fit: dict, score: dict, block_len: int = 1, n_bootstrap: int = 1000,
                                   seed: int = 0, verbose: bool = True) -> dict:
    """
    Does T add out-of-sample predictive information about a crash onset beyond rho (and controls)?

    fit / score: two blocks of windows, each a dict with
        'T'                PreCrash statistic per window
        'rho'              spectral radius per window (compute_spectral_radius_per_window)
        'Z'                optional {name: array} of controls (network controls, current drawdown, ...)
        'horizon_targets'  NetworkModel.horizon_targets(...) for those windows:
                           {k: {'y': crash flag k steps ahead, 'eligible': last observed step normal}}
    The logistic models are FITTED on the eligible windows of `fit` (the training and validation
    blocks, which precede the test block) and SCORED on the eligible windows of `score` (the whole
    test block). Nothing is fitted on the block that is scored, and the whole test block is
    available for scoring -- the earlier 70/30 split of the test block left too few crash onsets
    on either side.
    block_len: block length of the paired moving-block bootstrap over the scored windows.

    Per horizon the report has the AUC / Brier score of each model, and the paired-bootstrap test
    of H0 "T adds nothing" against rho alone and against rho + controls. `coef_combined` holds the
    standardised coefficients of the rho + T model: a NEGATIVE coefficient on T means the model
    uses T in the opposite direction to H1 (lower entropy before crashes).
    """
    T_f, rho_f, Z_f, ok_f = _design(fit)
    T_s, rho_s, Z_s, ok_s = _design(score)
    if set(Z_f) != set(Z_s):
        raise ValueError(f"fit and score blocks have different controls: {sorted(Z_f)} vs {sorted(Z_s)}")
    control_names = sorted(Z_f)
    has_controls = len(control_names) > 0
    # Market-state controls (e.g. the current scaled drawdown) are also tested on their own. The network
    # controls (density, total edge weight) are computed from the same graph as T, so on a sparse graph
    # they carry much of what the entropy measures and "T given all controls" partly tests T against itself.
    state_names = [name for name in control_names if name in STATE_CONTROLS]
    has_state = len(state_names) > 0
    has_vol = VOLATILITY_CONTROL in control_names
    competitors = [name for name in COMPETITORS if name in control_names]
    # the competitors (TGNN probability, simple graph statistics) are never part of the "all controls" set
    control_names = [name for name in control_names if name not in COMPETITORS]
    if verbose:
        dropped = int((~ok_f).sum() + (~ok_s).sum())
        if dropped:
            print(f"[incremental value] dropping {dropped} windows with a missing T / rho / control")
        print(f"[incremental value] H0: T provides no incremental predictive information conditional on spectral "
              f"radius{' (+ controls: ' + ', '.join(control_names) + ')' if has_controls else ''}; "
              f"models fitted on {int(ok_f.sum())} earlier windows, scored on {int(ok_s.sum())} test windows")

    report = {}
    for k in score['horizon_targets']:
        tf, ts = fit['horizon_targets'][k], score['horizon_targets'][k]
        mf, ms = ok_f & tf['eligible'], ok_s & ts['eligible']
        y_f, y_s = tf['y'][mf].astype(int), ts['y'][ms].astype(int)
        if len(y_f) < 2 or len(y_s) < 2 or len(np.unique(y_f)) < 2 or len(np.unique(y_s)) < 2:
            report[k] = {'warning': f'no crash onset (or only onsets) in the fitting block ({int(y_f.sum())} of '
                                    f'{len(y_f)}) or in the scoring block ({int(y_s.sum())} of {len(y_s)})'}
            if verbose:
                print(f"  [t+{k}] SKIPPED -- {report[k]['warning']}")
            continue

        names = {'rho': ['rho'], 'H': ['T'], 'combined': ['rho', 'T'],
                 'rho_plus_controls': ['rho'] + control_names, 'combined_plus_controls': ['rho', 'T'] + control_names,
                 'state': list(state_names), 'H_plus_state': ['T'] + state_names,
                 'rho_plus_state': ['rho'] + state_names, 'combined_plus_state': ['rho', 'T'] + state_names,
                 'vol': [VOLATILITY_CONTROL], 'H_plus_vol': ['T', VOLATILITY_CONTROL],
                 'rho_plus_vol': ['rho', VOLATILITY_CONTROL]}
        for name in competitors:
            names[COMPETITORS[name][0]] = [name]
            names[f'H_plus_{COMPETITORS[name][0]}'] = ['T', name]

        def designs(T, rho, Z, m):
            cols = [Z[name][m] for name in control_names]
            d = {'rho': rho[m].reshape(-1, 1), 'H': T[m].reshape(-1, 1), 'combined': np.column_stack([rho[m], T[m]])}
            if has_controls:
                d['rho_plus_controls'] = np.column_stack([rho[m]] + cols)
                d['combined_plus_controls'] = np.column_stack([rho[m], T[m]] + cols)
            if has_state:
                state_cols = [Z[name][m] for name in state_names]
                d['state'] = np.column_stack(state_cols)                      # market state alone
                d['H_plus_state'] = np.column_stack([T[m]] + state_cols)
                d['rho_plus_state'] = np.column_stack([rho[m]] + state_cols)
                d['combined_plus_state'] = np.column_stack([rho[m], T[m]] + state_cols)
            if has_vol:
                vol = Z[VOLATILITY_CONTROL][m]
                d['vol'] = vol.reshape(-1, 1)
                d['H_plus_vol'] = np.column_stack([T[m], vol])
                d['rho_plus_vol'] = np.column_stack([rho[m], vol])
            for name in competitors:
                design, values = COMPETITORS[name][0], Z[name][m]
                d[design] = values.reshape(-1, 1)
                d[f'H_plus_{design}'] = np.column_stack([T[m], values])
            return d
        X_f, X_s = designs(T_f, rho_f, Z_f, mf), designs(T_s, rho_s, Z_s, ms)
        fitted = {name: _fit_logreg(X, y_f) for name, X in X_f.items()}
        evals = {name: _eval(fitted[name], X_s[name], y_s) for name in X_s}

        def paired(base, chal):
            if evals[base]['prob'] is None or evals[chal]['prob'] is None:
                return None
            return _bootstrap_auc_brier_diff(y_s, evals[base]['prob'], evals[chal]['prob'],
                                             n_bootstrap=n_bootstrap, seed=seed, block_len=block_len)

        clf_combined = fitted['combined']
        report[k] = {
            'n_fit': int(len(y_f)), 'n_pos_fit': int(y_f.sum()), 'n_test': int(len(y_s)), 'n_pos_test': int(y_s.sum()),
            'controls': control_names, 'state_controls': state_names if has_state else [],
            'incremental_H_given_rho_and_state': paired('rho_plus_state', 'combined_plus_state') if has_state else None,
            # T and rho each tested against the market state ALONE, on equal footing
            'incremental_H_given_state': paired('state', 'H_plus_state') if has_state else None,
            'incremental_rho_given_state': paired('state', 'rho_plus_state') if has_state else None,
            # gain from adding each of T / rho / drawdown to every model that does not contain it
            'increments': {f'{added} | {given}': paired(base, chal) for added, given, base, chal in INCREMENTS
                           if base in evals and chal in evals},
            'auc': {name: e['auc'] for name, e in evals.items()},
            'brier': {name: e['brier'] for name, e in evals.items()},
            'incremental_H_given_rho': paired('rho', 'combined'),
            'incremental_H_given_rho_and_controls': paired('rho_plus_controls', 'combined_plus_controls')
            if has_controls else None,
            # standardised coefficients (features are z-scored inside the pipeline)
            'coef_combined': {name: float(c) for name, c in zip(['rho', 'T'], clf_combined[-1].coef_[0])}
            if clf_combined is not None else None,
            # standardised coefficients and intercept of EVERY fitted model, to compare signs and sizes across folds
            'coefficients': {name: {'intercept': float(np.ravel(f[-1].intercept_)[0]),
                                    **{v: float(c) for v, c in zip(names.get(name, []), f[-1].coef_[0])}}
                             for name, f in fitted.items() if f is not None},
            # out-of-sample outcomes and predicted probabilities, so that walk-forward folds can be pooled
            # (index: position of each scored window in the score block, to map the probabilities back to windows)
            'oos': {'y': y_s, 'prob': {name: e['prob'] for name, e in evals.items()}, 'index': np.flatnonzero(ms)},
        }
        if verbose:
            d, a_ = report[k]['incremental_H_given_rho'], report[k]['auc']
            msg = (f"  [t+{k}] fit on {len(y_f)} (onsets={int(y_f.sum())}), scored on {len(y_s)} "
                   f"(onsets={int(y_s.sum())}) | AUC rho={a_['rho']:.3f} T={a_['H']:.3f} combined={a_['combined']:.3f}")
            msg += f" | delta_AUC(T|rho)={d['mean_delta_auc']:.3f} p={d['p_value_auc']:.3f}" if d else \
                " | (bootstrap unavailable)"
            print(msg)
    return report


def print_incremental_summary(report: dict) -> None:
    print("\n" + "=" * 100 + "\nANALYSIS 4 -- INCREMENTAL PREDICTIVE VALUE / FORECAST ENCOMPASSING\n" + "=" * 100)
    print("H0: the PreCrash statistic T provides no incremental predictive information conditional on spectral radius")
    for k, r in report.items():
        print(f"\n[horizon = {k} step(s)]")
        if 'warning' in r:
            print(f"  {r['warning']}")
            continue
        print(f"  fitted on {r['n_fit']} windows ({r['n_pos_fit']} onsets); scored on {r['n_test']} "
              f"({r['n_pos_test']} onsets)")
        if r.get('coef_combined'):
            print(f"  standardised coefficients in rho + T model: rho={r['coef_combined']['rho']:+.3f}  "
                  f"T={r['coef_combined']['T']:+.3f}" + ("   [T enters NEGATIVELY: opposite to H1]"
                                                         if r['coef_combined']['T'] < 0 else ""))
        print(f"  AUC:   rho={r['auc']['rho']:.3f}  T={r['auc']['H']:.3f}  combined={r['auc']['combined']:.3f}"
              + (f"  rho+Z={r['auc']['rho_plus_controls']:.3f}  combined+Z={r['auc']['combined_plus_controls']:.3f}"
                 if 'rho_plus_controls' in r['auc'] else ""))
        print(f"  Brier: rho={r['brier']['rho']:.3f}  T={r['brier']['H']:.3f}  combined={r['brier']['combined']:.3f}"
              + (f"  rho+Z={r['brier']['rho_plus_controls']:.3f}  combined+Z={r['brier']['combined_plus_controls']:.3f}"
                 if 'rho_plus_controls' in r['brier'] else ""))
        d = r['incremental_H_given_rho']
        if d:
            print(f"  T | rho:      delta_AUC={d['mean_delta_auc']:+.3f} (p={d['p_value_auc']:.4f})   "
                  f"delta_Brier={d['mean_delta_brier']:+.4f} (p={d['p_value_brier']:.4f})")
        d2 = r['incremental_H_given_rho_and_controls']
        if d2:
            print(f"  T | rho + Z:  delta_AUC={d2['mean_delta_auc']:+.3f} (p={d2['p_value_auc']:.4f})   "
                  f"delta_Brier={d2['mean_delta_brier']:+.4f} (p={d2['p_value_brier']:.4f})")
    print("=" * 100)


# ======================================================================================
# Plot
# ======================================================================================

_BLUE, _RED, _GREEN = '#636EFA', '#EF553B', '#00CC96'


def plot_incremental_value(report: dict, outdir: str = './figures') -> Dict[str, go.Figure]:
    """outdir is resolved relative to the CALLER's cwd -- pass an absolute path if unsure."""
    import os
    os.makedirs(outdir, exist_ok=True)
    figs = {}

    valid_hs = [h for h, r in report.items() if 'warning' not in r]
    if not valid_hs:
        print("[plot_incremental_value] nothing to plot -- every horizon was skipped.")
        return figs

    # Figure 1: Out-of-sample AUC comparison across forecast horizons
    fig = go.Figure()
    for key, color, label in [('rho', _BLUE, RHO_HTML + ' only'), ('H', _RED, T_HTML + ' only'), ('combined', _GREEN, RHO_HTML + ' + ' + T_HTML)]:
        fig.add_trace(go.Bar(name=label, x=[f't+{h}' for h in valid_hs],
                             y=[report[h]['auc'][key] for h in valid_hs], marker=dict(color=color)))
    fig.add_hline(y=0.5, line=dict(color='black', dash='dash'), annotation=dict(text='chance'))
    fig.update_layout(title='Comparative Out-of-Sample Predictive Performance Across Forecast Horizons (AUC)',
                      barmode='group',
                      yaxis=dict(title='AUC', range=[0, 1]),
                      xaxis=dict(title='Forecast Horizon (Steps Ahead)', type='category'),
                      width=900, height=450, paper_bgcolor='white', plot_bgcolor='white')
    fig.write_image(f'{outdir}/incremental_auc.pdf'); figs['auc'] = fig

    # Figure 2: Incremental AUC (delta AUC) with moving-block bootstrap p-values
    fig = go.Figure()
    for key, label in [('incremental_H_given_rho', T_HTML + ' given ' + RHO_HTML),
                       ('incremental_H_given_rho_and_controls', T_HTML + ' given ' + RHO_HTML + ' + controls')]:
        res = [report[h][key] for h in valid_hs]
        if not any(res):
            continue
        deltas = [r['mean_delta_auc'] if r else np.nan for r in res]
        pvals = [r['p_value_auc'] if r else np.nan for r in res]
        fig.add_trace(go.Bar(name=label, x=[f't+{h}' for h in valid_hs], y=deltas,
                             marker=dict(color=[_GREEN if (np.isfinite(p) and p < 0.05) else _RED for p in pvals],
                                         pattern=dict(shape='' if key == 'incremental_H_given_rho' else '/')),
                             text=[f'p={p:.3f}' if np.isfinite(p) else 'n/a' for p in pvals], textposition='outside'))
    fig.add_hline(y=0, line=dict(color='black', dash='dash'))
    fig.update_layout(title='Marginal Out-of-Sample Predictive Contribution (ΔAUC) of ' + T_HTML + '<br>'
                            'Conditional on the Spectral Radius and Control Covariates'
                            '<br><sup>Green: p < 0.05 (paired block bootstrap); hatched: with control covariates</sup>',
                      barmode='group',
                      yaxis=dict(title='Δ AUC'),
                      xaxis=dict(title='Forecast Horizon (Steps Ahead)', type='category'),
                      width=900, height=500, margin=dict(t=110), paper_bgcolor='white', plot_bgcolor='white')
    fig.write_image(f'{outdir}/incremental_delta_auc.pdf'); figs['delta_auc'] = fig

    print(f"[plot_incremental_value] saved 2 figures to {outdir}/")
    return figs