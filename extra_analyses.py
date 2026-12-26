"""
extra_analyses.py

Referee follow-ups computed from the saved out-of-sample windows of a walk-forward run
(figures_pooled/walk_forward_windows.parquet): no network, model or SLURM job is rerun. Writes <outdir>/extra_analyses.md
(+ .json). Usage:

    python3 extra_analyses.py figures_pooled/walk_forward_windows.parquet [--outdir DIR] [--n_boot 1000]

Sections (major comments of the referee report):
  A. crash threshold kappa (bounds recovered from the saved scaled drawdown and labels), depth of the crash episodes and
     classification of known stress days                                                    (comments 3, minor 5)
  B. placebo: the same rolling-percentile test applied to realised volatility and to pure noise (calibration is a
     property of the procedure, not of T)                                                   (comment 1)
  C. untested hours (no edge survives): are they missing at random? and the test with H = 0 for an empty graph
                                                                                             (comment 6)
  D. results restricted to hours at which the network has its fifteen nodes (from 7 January 2024 12:00)
                                                                                             (comment 4)
  E. forecast comparisons beyond Delta AUC: 95% block-bootstrap intervals of Delta AUC, Diebold-Mariano tests on the log
     score and the Brier score, Clark-West tests for nested models, and AUCs averaged over folds  (comment 7)
  F. economic value at matched exposure, and an event study of returns and volatility after alarms  (comment 10)
  G. what drives H: its correlation with the density (degree) and the evenness of the same graph, the share of its
     variance they explain, and the same test applied to each of them                     (comment 8)
     (needs the te_* columns that main.py saves in walk_forward_windows.parquet)
"""

import argparse
import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ALPHAS = (0.01, 0.05, 0.10)
HORIZONS = (1, 6, 12, 24)
R_HOURS = 720                 # reference window of the test (30 days)
MIN_POOL = 30
BLOCK = 8                     # moving-block length (hours), as in the paper
HAC_LAG = 24                  # Newey-West lag (hours) for the Diebold-Mariano and Clark-West tests
FULL_NETWORK_FROM = pd.Timestamp('2024-01-07 12:00', tz='UTC')   # perpetuals enter 6 Jan 12:00 + 24 h window
STRESS_DAYS = ('2024-08-05', '2025-02-03', '2025-10-10')
MECHANISM = ('te_density', 'te_evenness', 'te_concentration')   # summaries of the same graph as H (section G)
# (label, baseline design, challenger design) of the logistic models saved as prob_<design>_h<k>
PAIRS = [('T added to drawdown', 'state', 'H_plus_state'), ('T added to rho', 'rho', 'combined'),
         ('T added to rho + drawdown', 'rho_plus_state', 'combined_plus_state'),
         ('T added to volatility', 'vol', 'H_plus_vol'), ('T added to TGNN', 'fc', 'H_plus_fc'),
         ('drawdown added to T', 'H', 'H_plus_state'), ('rho added to T', 'H', 'combined'),
         ('volatility added to T', 'H', 'H_plus_vol'), ('TE concentration added to T', 'H', 'H_plus_te_concentration')]


# ======================================================================================================================
# helpers
# ======================================================================================================================

def _utc(ts) -> pd.DatetimeIndex:
    ts = pd.DatetimeIndex(pd.to_datetime(ts))
    return ts.tz_localize('UTC') if ts.tz is None else ts.tz_convert('UTC')


def _block_idx(n: int, block: int, rng) -> np.ndarray:
    block = int(np.clip(block, 1, max(n, 1)))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def _rate_ci(x: np.ndarray, n_boot: int, seed: int = 0) -> tuple:
    """Mean of a 0/1 series (in time order) with its 95% moving-block-bootstrap interval."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float('nan'), (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    draws = [x[_block_idx(len(x), BLOCK, rng)].mean() for _ in range(n_boot)]
    return float(x.mean()), (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))


def _auc(y, s) -> float:
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float('nan')


def _crash_state(w: pd.DataFrame) -> pd.Series:
    """C_s on the hourly grid: the label of the window at s - 1 hour is C_s."""
    c = pd.Series(w['label'].to_numpy(dtype=float), index=_utc(w['timestamp']) + pd.Timedelta(hours=1))
    return c[~c.index.duplicated()]


def _episodes(c: pd.Series) -> pd.Series:
    """Episode id of every crash hour (runs of consecutive crash hours on the hourly grid), NaN elsewhere."""
    c = c.sort_index()
    grid = pd.date_range(c.index[0], c.index[-1], freq='1h')
    x = c.reindex(grid).fillna(0).to_numpy() > 0.5
    start = x & ~np.r_[False, x[:-1]]
    ids = np.where(x, np.cumsum(start), np.nan)
    return pd.Series(ids, index=grid)


def _hac_t(d: np.ndarray, lag: int = HAC_LAG) -> tuple:
    """Mean of d, Newey-West t-statistic and one-sided p-value of H0: E[d] <= 0."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float('nan'), float('nan'), float('nan')
    e = d - d.mean()
    v = e @ e / n
    for l in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    se = np.sqrt(max(v, 1e-300) / n)
    t = d.mean() / se
    return float(d.mean()), float(t), float(1 - stats.norm.cdf(t))


# ======================================================================================================================
# the rolling-percentile test on any statistic (used for the placebos and for H = 0 on empty graphs)
# ======================================================================================================================

def rolling_test(stat: np.ndarray, label: np.ndarray, ts: pd.DatetimeIndex, R: int = R_HOURS,
                 min_pool: int = MIN_POOL) -> Dict[str, np.ndarray]:
    """
    p_t = (1 + #{s in N_t: S_s >= S_t}) / (|N_t| + 1) and rejection at the empirical (1 - alpha) quantile, where N_t are
    the dates s with label 0 (normal regime), a finite statistic, and t - R hours <= s <= t - 1 hour (label known by t).
    Dates with fewer than `min_pool` reference dates are not tested.
    """
    stat, label = np.asarray(stat, dtype=float), np.asarray(label, dtype=float)
    t_ns = ts.as_unit('ns').asi8                  # nanoseconds whatever the stored resolution
    hour = 3_600 * 10 ** 9
    lo = np.searchsorted(t_ns, t_ns - R * hour, side='left')
    hi = np.searchsorted(t_ns, t_ns - hour, side='right')
    normal = (label == 0) & np.isfinite(stat)
    p = np.full(len(stat), np.nan)
    reject = {a: np.zeros(len(stat), dtype=bool) for a in ALPHAS}
    for i in range(len(stat)):
        if not np.isfinite(stat[i]):
            continue
        ref = stat[lo[i]:hi[i]][normal[lo[i]:hi[i]]]
        if len(ref) < min_pool:
            continue
        p[i] = (1 + np.sum(ref >= stat[i])) / (len(ref) + 1)
        centre = ref.mean()
        for a in ALPHAS:
            reject[a][i] = stat[i] - centre > np.quantile(ref - centre, 1 - a)
    return {'p': p, 'reject': reject}


def test_summary(w: pd.DataFrame, p: np.ndarray, reject: Dict[float, np.ndarray], n_boot: int, stat=None) -> dict:
    """Size (critical-value rule and p-value rule) on normal dates, KS distance, power and false alarms by horizon."""
    tested = np.isfinite(p)
    normal = tested & (w['label'].to_numpy() == 0)
    out = {'n_tested': int(tested.sum()), 'n_normal': int(normal.sum()),
           'ks': float(stats.kstest(p[normal], 'uniform').statistic) if normal.sum() > 10 else float('nan'),
           'size': {}, 'size_p': {}, 'power': {}}
    for a in ALPHAS:
        out['size'][a] = _rate_ci(reject[a][normal], n_boot)
        out['size_p'][a] = _rate_ci(p[normal] <= a, n_boot)
    for k in HORIZONS:
        if f'y_h{k}' not in w:
            continue
        y, el = w[f'y_h{k}'].to_numpy(), w[f'eligible_h{k}'].to_numpy(dtype=bool) & tested
        on, quiet = el & (y == 1), el & (y == 0)
        out['power'][k] = {'n_onset_dates': int(on.sum()), 'power_10': float(reject[0.10][on].mean()) if on.any() else None,
                           'false_alarm_10': float(reject[0.10][quiet].mean()) if quiet.any() else None,
                           'auc': _auc(y[on | quiet], (1 - p if stat is None else stat)[on | quiet])}
    return out


# ======================================================================================================================
# A. kappa, depth of the episodes, known stress days
# ======================================================================================================================

def crash_definition(w: pd.DataFrame) -> dict:
    c = _crash_state(w)
    z = pd.Series(w['scaled_drawdown'].to_numpy(dtype=float), index=_utc(w['timestamp']))
    z = z[~z.index.duplicated()]
    both = pd.concat([c.rename('C'), z.rename('z')], axis=1, sort=True).dropna()
    prev = both['C'].shift(1)
    onset = (both['C'] == 1) & (prev == 0)
    calm = both['C'] == 0
    # C_s = 1 iff z_u <= -kappa for some u in [s - 5, s]: at an onset z_s <= -kappa, and at a calm hour z_s > -kappa
    kappa_hi = float((-both.loc[onset, 'z']).min()) if onset.any() else float('nan')
    kappa_lo = float((-both.loc[calm, 'z']).max()) if calm.any() else float('nan')
    # index level from the next-hour returns (log), per contiguous stretch of hours; drawdown from the trailing 24-hour
    # maximum, as in Equation (1)
    r = pd.Series(w['ret_next'].to_numpy(dtype=float), index=_utc(w['timestamp']))
    r = r[~r.index.duplicated()].sort_index()
    grid = pd.date_range(r.index[0], r.index[-1] + pd.Timedelta(hours=1), freq='1h')
    lp = pd.Series(np.nan, index=grid)
    seg = (r.index.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    for _, rr in r.groupby(seg.to_numpy()):
        path = np.r_[0.0, np.cumsum(rr.to_numpy())]
        lp.loc[pd.date_range(rr.index[0], periods=len(path), freq='1h')] = path
    price = np.exp(lp)
    dd = price / price.rolling(25, min_periods=1).max() - 1
    ep = _episodes(c)
    depth = pd.concat([ep.rename('ep'), dd.rename('dd')], axis=1, sort=True).dropna().groupby('ep')['dd'].min() * 100
    days = {}
    for d in STRESS_DAYS:
        day = c[(c.index >= pd.Timestamp(d, tz='UTC')) & (c.index < pd.Timestamp(d, tz='UTC') + pd.Timedelta(days=1))]
        days[d] = None if day.empty else int(day.sum())
    deepest = depth.sort_values().head(10)
    first_hour = ep.dropna().groupby(ep.dropna()).apply(lambda s: s.index[0])
    return {'kappa_bounds': [kappa_lo, kappa_hi], 'n_episodes': int(ep.nunique()),
            'depth_pct': {'n': int(depth.notna().sum()), 'min': float(depth.min()), 'q25': float(depth.quantile(0.25)),
                          'median': float(depth.median()), 'q75': float(depth.quantile(0.75)), 'max': float(depth.max())},
            'crash_hours_on_stress_days': days,
            'deepest': [{'start': str(first_hour.get(e, ''))[:16], 'depth_pct': float(v)} for e, v in deepest.items()]}


# ======================================================================================================================
# E. forecast comparisons
# ======================================================================================================================

def forecast_tests(w: pd.DataFrame, n_boot: int) -> dict:
    out = {}
    rng = np.random.default_rng(0)
    for k in HORIZONS:
        out[k] = {}
        for name, base, chal in PAIRS:
            pb, pc = f'prob_{base}_h{k}', f'prob_{chal}_h{k}'
            if pb not in w or pc not in w:
                continue
            y = w[f'y_h{k}'].to_numpy(dtype=float)
            b, c = w[pb].to_numpy(dtype=float), w[pc].to_numpy(dtype=float)
            ok = np.isfinite(y) & np.isfinite(b) & np.isfinite(c)
            y, b, c = y[ok], np.clip(b[ok], 1e-6, 1 - 1e-6), np.clip(c[ok], 1e-6, 1 - 1e-6)
            if len(np.unique(y)) < 2:
                continue
            d_auc = roc_auc_score(y, c) - roc_auc_score(y, b)
            draws = []
            for _ in range(n_boot):
                i = _block_idx(len(y), BLOCK, rng)
                if len(np.unique(y[i])) == 2:
                    draws.append(roc_auc_score(y[i], c[i]) - roc_auc_score(y[i], b[i]))
            ll = lambda p_: y * np.log(p_) + (1 - y) * np.log(1 - p_)
            log_score = _hac_t(ll(c) - ll(b))                       # > 0: challenger better
            brier = _hac_t((y - b) ** 2 - (y - c) ** 2)             # > 0: challenger better
            cw = _hac_t((y - b) ** 2 - ((y - c) ** 2 - (b - c) ** 2))   # Clark-West adjusted MSPE difference
            out[k][name] = {'n': int(len(y)), 'onsets': int(y.sum()), 'delta_auc': float(d_auc),
                            'delta_auc_ci': [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
                            'log_score': log_score, 'brier': brier, 'clark_west': cw}
        # AUC of each model averaged over folds, next to the pooled AUC
        models = sorted({c[len('prob_'):-len(f'_h{k}')] for c in w.columns if c.startswith('prob_') and c.endswith(f'_h{k}')})
        out[k]['_fold_auc'] = {}
        for m in models:
            col = f'prob_{m}_h{k}'
            per = [_auc(g[f'y_h{k}'], g[col]) for _, g in w.groupby('fold')]
            per = [a for a in per if np.isfinite(a)]
            out[k]['_fold_auc'][m] = {'pooled': _auc(w[f'y_h{k}'], w[col]), 'fold_mean': float(np.mean(per)) if per else float('nan'),
                                      'fold_min': float(np.min(per)) if per else float('nan'),
                                      'fold_max': float(np.max(per)) if per else float('nan')}
    return out


# ======================================================================================================================
# F. economic value at matched exposure, event study
# ======================================================================================================================

def economic_extras(w: pd.DataFrame, n_boot: int) -> dict:
    from NetworkAnalysisTools.EconomicValue import (rolling_quantile_alarm, exposure_from_alarms, strategy_returns,
                                                    performance, bootstrap_differences, HOLD_HOURS, LOOKBACK_HOURS)
    w = w.sort_values('timestamp').reset_index(drop=True)
    simple = np.expm1(w['ret_next'].astype(float))
    test_alarm = pd.Series(np.isfinite(w['T']) & np.isfinite(w['crit_0.05']) & (w['T'] > w['crit_0.05']), index=w.index)
    test_expo = exposure_from_alarms(test_alarm, HOLD_HOURS, 0.0)
    target = float((test_expo < 1).mean())
    signals = {'T (rolling quantile)': w['T'], 'rho': w.get('rho'), 'drawdown': -w['scaled_drawdown'],
               'volatility': w['realised_volatility']}
    res = {'target_share_derisked': target, 'strategies': {}, 'vs_test': {}}
    test_ret = strategy_returns(test_expo, simple)
    res['strategies']['Test'] = performance(test_ret, test_expo, test_alarm)
    for name, s in signals.items():
        if s is None or s.notna().sum() < LOOKBACK_HOURS // 4:
            continue
        best = None
        for q in np.linspace(0.50, 0.995, 100):            # quantile whose hours de-risked match the test's
            alarm = rolling_quantile_alarm(s.astype(float), q, LOOKBACK_HOURS)
            share = float((exposure_from_alarms(alarm, HOLD_HOURS, 0.0) < 1).mean())
            if best is None or abs(share - target) < abs(best[1] - target):
                best = (q, share, alarm)
        q, share, alarm = best
        expo = exposure_from_alarms(alarm, HOLD_HOURS, 0.0)
        ret = strategy_returns(expo, simple)
        res['strategies'][name] = {**performance(ret, expo, alarm), 'quantile': float(q)}
        res['vs_test'][name] = bootstrap_differences(test_ret, ret, block=168, n_boot=n_boot)
    # event study: after the first alarm of a run (no alarm in the previous HOLD_HOURS hours)
    logret = w['ret_next'].astype(float).to_numpy()
    events = {}
    alarms = {'Test': test_alarm}
    for name, s in signals.items():
        if s is not None and s.notna().sum() >= LOOKBACK_HOURS // 4:
            alarms[name] = rolling_quantile_alarm(s.astype(float), 0.95, LOOKBACK_HOURS)
    ts = _utc(w['timestamp'])
    for name, alarm in alarms.items():
        a = alarm.to_numpy(dtype=bool)
        recent = pd.Series(a).shift(1).rolling(HOLD_HOURS, min_periods=1).max().fillna(0).to_numpy() > 0
        starts = np.flatnonzero(a & ~recent)
        events[name] = {'n_events': int(len(starts))}
        for h in (1, 6, 12, 24):
            cum, vol = [], []
            for i in starts:
                if i + h <= len(logret) and (ts[min(i + h - 1, len(ts) - 1)] - ts[i]) == pd.Timedelta(hours=h - 1):
                    seg = logret[i:i + h]
                    if np.isfinite(seg).all():
                        cum.append(seg.sum())
                        vol.append(np.sqrt(np.mean(seg ** 2)))
            all_cum = pd.Series(logret).rolling(h).sum().shift(-(h - 1)).dropna().to_numpy()
            all_vol = np.sqrt(pd.Series(logret ** 2).rolling(h).mean().shift(-(h - 1)).dropna().to_numpy())
            cum, vol = np.asarray(cum), np.asarray(vol)
            rng = np.random.default_rng(h)
            boot = [cum[rng.integers(0, len(cum), len(cum))].mean() for _ in range(n_boot)] if len(cum) > 1 else [np.nan]
            events[name][h] = {'n': int(len(cum)), 'mean_return_pct': float(100 * cum.mean()) if len(cum) else None,
                               'ci_pct': [float(100 * np.nanquantile(boot, 0.025)), float(100 * np.nanquantile(boot, 0.975))],
                               'unconditional_return_pct': float(100 * all_cum.mean()),
                               'hourly_vol_pct': float(100 * vol.mean()) if len(vol) else None,
                               'unconditional_hourly_vol_pct': float(100 * all_vol.mean())}
    res['events'] = events
    return res


# ======================================================================================================================
# report
# ======================================================================================================================

def run(path: str, outdir: Optional[str] = None, n_boot: int = 1000) -> dict:
    w = pd.read_parquet(path).sort_values('timestamp').reset_index(drop=True)
    outdir = outdir or os.path.dirname(os.path.abspath(path))
    ts = _utc(w['timestamp'])
    label = w['label'].to_numpy(dtype=float)
    res = {'source': os.path.abspath(path), 'n_windows': int(len(w))}
    res['A_crash_definition'] = crash_definition(w)
    # the test itself, recomputed on the pooled file (sanity check: close to the reported results)
    saved = {'p': w['p_value'].to_numpy(dtype=float),
             'reject': {a: (np.isfinite(w['T']) & np.isfinite(w[f'crit_{a:g}']) & (w['T'] > w[f'crit_{a:g}'])).to_numpy()
                        for a in ALPHAS}}
    res['test_reported'] = test_summary(w, saved['p'], saved['reject'], n_boot, stat=w['T'].to_numpy(dtype=float))
    rec = rolling_test(w['H'].to_numpy(dtype=float), label, ts)
    res['test_recomputed'] = test_summary(w, rec['p'], rec['reject'], n_boot, stat=w['H'].to_numpy(dtype=float))
    # B. placebos
    rv = w['realised_volatility'].to_numpy(dtype=float)
    plc = rolling_test(rv, label, ts)
    res['B_placebo_volatility'] = test_summary(w, plc['p'], plc['reject'], n_boot, stat=rv)
    noise = np.random.default_rng(1).standard_normal(len(w))
    pln = rolling_test(noise, label, ts)
    res['B_placebo_noise'] = test_summary(w, pln['p'], pln['reject'], n_boot, stat=noise)
    # C. untested hours
    untested = ~np.isfinite(w['T'].to_numpy(dtype=float))
    grp = lambda m: {'share_of_hours': float(m.mean()), 'crash_share_next_hour': float(np.nanmean(label[m])),
                     'mean_scaled_drawdown': float(np.nanmean(w['scaled_drawdown'].to_numpy()[m])),
                     'mean_volatility': float(np.nanmean(rv[m])),
                     'onset_share_t1': float(np.nanmean((w['y_h1'].to_numpy() == 1)[m & w['eligible_h1'].to_numpy(dtype=bool)]))}
    res['C_untested'] = {'tested': grp(~untested), 'untested': grp(untested)}
    h0 = np.where(untested, 0.0, w['H'].to_numpy(dtype=float))
    hz = rolling_test(h0, label, ts)
    res['C_empty_graph_H0'] = test_summary(w, hz['p'], hz['reject'], n_boot, stat=h0)
    # D. full network only
    full = (ts >= FULL_NETWORK_FROM)
    wf = w.loc[full].reset_index(drop=True)
    res['D_full_network'] = test_summary(wf, saved['p'][full], {a: v[full] for a, v in saved['reject'].items()}, n_boot,
                                         stat=wf['T'].to_numpy(dtype=float))
    res['D_full_network']['from'] = str(FULL_NETWORK_FROM)
    # G. degree vs evenness
    parts = [c for c in MECHANISM if c in w and w[c].notna().any()]
    if parts:
        H = w['H'].to_numpy(dtype=float)
        X = w[parts].to_numpy(dtype=float)
        ok = np.isfinite(H) & np.isfinite(X).all(axis=1)
        G = {'n': int(ok.sum()), 'corr_with_H': {c: float(np.corrcoef(H[ok], X[ok, i])[0, 1]) for i, c in enumerate(parts)},
             'r2': {}, 'tests': {}}
        for cols in [[c] for c in parts] + ([parts] if len(parts) > 1 else []):
            A_ = np.column_stack([np.ones(ok.sum())] + [w[c].to_numpy(dtype=float)[ok] for c in cols])
            beta, *_ = np.linalg.lstsq(A_, H[ok], rcond=None)
            G['r2'][' + '.join(cols)] = float(1 - np.var(H[ok] - A_ @ beta) / np.var(H[ok]))
        for c in parts:
            x = w[c].to_numpy(dtype=float)
            t_ = rolling_test(x, label, ts)
            G['tests'][c] = test_summary(w, t_['p'], t_['reject'], n_boot, stat=x)
        res['G_mechanism'] = G
    # E, F
    res['E_forecast_tests'] = forecast_tests(w, n_boot)
    if 'ret_next' in w and w['ret_next'].notna().any():
        res['F_economic'] = economic_extras(w, min(n_boot, 500))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'extra_analyses.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
    write_report(res, os.path.join(outdir, 'extra_analyses.md'))
    return res


def write_report(r: dict, path: str) -> str:
    f = lambda x, s='.3f': 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, s)
    ci = lambda c: f"[{f(c[0])}, {f(c[1])}]"
    L = ["# Referee follow-ups from the saved out-of-sample windows", "", f"Source: `{r['source']}` ({r['n_windows']} windows).", ""]
    A = r['A_crash_definition']
    L += ["## A. Crash definition", "",
          f"- kappa lies in ({f(A['kappa_bounds'][0], '.4f')}, {f(A['kappa_bounds'][1], '.4f')}] (from the scaled drawdown at "
          "crash onsets and at calm hours).",
          f"- {A['n_episodes']} episodes; depth (largest drawdown from the trailing 24-hour maximum during the episode, %): "
          f"min {f(A['depth_pct']['min'], '.2f')}, 25% {f(A['depth_pct']['q25'], '.2f')}, median {f(A['depth_pct']['median'], '.2f')}, "
          f"75% {f(A['depth_pct']['q75'], '.2f')}, max {f(A['depth_pct']['max'], '.2f')}.",
          "- Crash hours on known stress days: " + ", ".join(f"{d}: {v if v is not None else 'outside sample'}"
                                                            for d, v in A['crash_hours_on_stress_days'].items()) + ".",
          "- Deepest episodes: " + "; ".join(f"{e['start']} ({f(e['depth_pct'], '.2f')}%)" for e in A['deepest']) + ".", ""]

    def test_rows(title, t):
        rows = [f"| {title} | {t['n_normal']} | " + " | ".join(f"{f(t['size'][a][0])} {ci(t['size'][a][1])}" for a in ALPHAS)
                + f" | {f(t['ks'])} | " + " | ".join(
                    f"{f(t['power'][k]['power_10'])} / {f(t['power'][k]['false_alarm_10'])} / {f(t['power'][k]['auc'])}"
                    if k in t['power'] else 'n/a' for k in HORIZONS) + " |"]
        return rows
    L += ["## B-D. The test on different statistics and samples", "",
          "Size: critical-value rule on normal dates (95% moving-block interval). Power / false alarms at alpha = 0.10 and "
          "AUC by horizon.", "",
          "| statistic / sample | normal dates | size 1% | size 5% | size 10% | KS | " + " | ".join(f"t+{k}" for k in HORIZONS) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(HORIZONS)]
    for key, title in (('test_reported', 'T, as reported'), ('test_recomputed', 'T, recomputed on the pooled file'),
                       ('B_placebo_volatility', 'placebo: realised volatility'), ('B_placebo_noise', 'placebo: pure noise'),
                       ('C_empty_graph_H0', 'T with H = 0 for empty graphs'),
                       ('D_full_network', 'T, fifteen-node hours only')):
        L += test_rows(title, r[key])
    C = r['C_untested']
    L += ["", "## C. Untested hours (no edge survives the edge test)", "",
          "| | share of hours | crash next hour | mean scaled drawdown | mean volatility | onset share (t+1) |",
          "|---|---|---|---|---|---|"]
    for k_ in ('tested', 'untested'):
        c = C[k_]
        L.append(f"| {k_} | {f(c['share_of_hours'])} | {f(c['crash_share_next_hour'])} | {f(c['mean_scaled_drawdown'])} | "
                 f"{f(c['mean_volatility'], '.5f')} | {f(c['onset_share_t1'])} |")
    L += ["", "## E. Forecast comparisons", "",
          f"One-sided tests of H0: the challenger is no better. Diebold-Mariano / Clark-West statistics with Newey-West "
          f"standard errors (lag {HAC_LAG} hours); Delta AUC with a 95% moving-block-bootstrap interval.", ""]
    for k, rows in r['E_forecast_tests'].items():
        L += [f"### t+{k}", "", "| comparison | Delta AUC [95% CI] | log score diff (p) | Brier diff (p) | Clark-West (p) |",
              "|---|---|---|---|---|"]
        for name, d in rows.items():
            if name.startswith('_'):
                continue
            L.append(f"| {name} | {f(d['delta_auc'], '+.3f')} {ci(d['delta_auc_ci'])} | {f(d['log_score'][0], '+.5f')} "
                     f"({f(d['log_score'][2])}) | {f(d['brier'][0], '+.5f')} ({f(d['brier'][2])}) | "
                     f"{f(d['clark_west'][0], '+.6f')} ({f(d['clark_west'][2])}) |")
        fa = rows.get('_fold_auc', {})
        L += ["", "AUC pooled vs averaged over folds (min-max): " + "; ".join(
            f"{m}: {f(v['pooled'])} vs {f(v['fold_mean'])} ({f(v['fold_min'])}-{f(v['fold_max'])})" for m, v in fa.items()), ""]
    if 'G_mechanism' in r:
        G = r['G_mechanism']
        L += ["## G. Density (degree) versus evenness", "",
              f"On {G['n']} tested hours. Correlation with H: " + "; ".join(f"{c} {f(v)}" for c, v in G['corr_with_H'].items())
              + ". Share of the variance of H explained (OLS R2): " + "; ".join(f"{c} {f(v)}" for c, v in G['r2'].items()) + ".",
              "", "The test of section B-D applied to each summary in place of H:", "",
              "| statistic | normal dates | size 1% | size 5% | size 10% | KS | " + " | ".join(f"t+{k}" for k in HORIZONS) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(HORIZONS)]
        for c, t in G['tests'].items():
            L += test_rows(c, t)
        L.append("")
    if 'F_economic' in r:
        F = r['F_economic']
        L += ["## F. Economic value", "", f"Matched exposure: each signal's alarm quantile is chosen so that it de-risks the same "
              f"share of hours as the test ({f(100 * F['target_share_derisked'], '.1f')}%), exposure 0 for six hours after an alarm.", "",
              "| strategy | quantile | hours de-risked | Sharpe | max drawdown | test minus strategy: Sharpe [95% CI] |", "|---|---|---|---|---|---|"]
        for name, p_ in F['strategies'].items():
            d = F['vs_test'].get(name, {}).get('sharpe')
            L.append(f"| {name} | {f(p_.get('quantile'))} | {f(100 * p_.get('share_derisked', float('nan')), '.1f')}% | "
                     f"{f(p_.get('sharpe'), '.2f')} | {f(100 * p_.get('max_drawdown', float('nan')), '.1f')}% | "
                     + (f"{f(d['diff'], '+.2f')} {ci(d['ci'])}" if d else '--') + " |")
        L += ["", "Event study: mean cumulative log return (%) and mean hourly volatility (%) over the h hours after the first "
              "alarm of a run (95% interval over events), against all hours.", "",
              "| signal | events | " + " | ".join(f"return {h}h" for h in (1, 6, 12, 24)) + " | " + " | ".join(f"vol {h}h" for h in (1, 24)) + " |",
              "|---|---|" + "---|" * 6]
        for name, e in F['events'].items():
            L.append(f"| {name} | {e['n_events']} | " + " | ".join(
                f"{f(e[h]['mean_return_pct'], '+.3f')} {ci(e[h]['ci_pct'])} (all {f(e[h]['unconditional_return_pct'], '+.3f')})"
                for h in (1, 6, 12, 24)) + " | " + " | ".join(
                f"{f(e[h]['hourly_vol_pct'], '.3f')} (all {f(e[h]['unconditional_hourly_vol_pct'], '.3f')})" for h in (1, 24)) + " |")
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print(f"[extra_analyses] saved {path}")
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('windows', help='walk_forward_windows.parquet of a walk-forward run')
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--n_boot', type=int, default=1000)
    a = ap.parse_args()
    run(a.windows, a.outdir, a.n_boot)
