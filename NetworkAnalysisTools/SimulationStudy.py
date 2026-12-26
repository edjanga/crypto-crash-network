"""
SimulationStudy.py

Monte Carlo study of the PreCrash test under a KNOWN data-generating process, for networks of
increasing size. It answers two questions the real data cannot:

  1. Size   -- when every window comes from the normal regime, does the test reject at its nominal level?
  2. Power  -- when information flow really is more diffuse, how often does the test reject, and how does
               that change with the strength of the departure and with the number of nodes N?

The procedure applied to the simulated data is the one applied to the real data:
  * graphs are effective transfer-entropy graphs with a noise floor of time-shuffled surrogates
    (Models.transfer_entropy_matrix_numpy, n_surrogates > 0);
  * the entropy is normalised by log(N - 1) (Models.graph_entropy, normalise='size');
  * the statistic is T = H(G) - mean entropy of a pool of normal-regime graphs, and H0 is rejected when T
    exceeds the empirical (1 - alpha) quantile of H - mean over that pool.

Data-generating process (one window = `n_obs` observations of N series, independent across windows):

    x_t = x_{t-1} A + e_t,     e_t ~ N(0, I),     A[i, j] = effect of series i on series j.

  normal regime   : each series drives ONE other (i -> i+1) with coefficient `primary`  -> concentrated flow
  stressed regime : in addition, each series drives `n_extra` further series (i -> i+2, ..., i+1+n_extra)
                    with coefficient b > 0                                              -> diffuse flow
The strength b indexes the alternative; b = 0 is the null. The largest eigenvalue of A in modulus is
primary + n_extra * b, which must stay below one.

What this study does and does not show: it shows that the test has correct size and power against the
alternative it was designed for, on data whose structure is known. It says nothing about whether real
crashes make information flow more diffuse. Simulated windows are independent, whereas real consecutive
windows overlap, so the real-data intervals (block and episode bootstrap) are not needed here.
"""

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from NetworkAnalysisTools.DisplayNames import T_HTML
from NetworkAnalysisTools.LatexTables import export_latex
from joblib import Parallel, delayed
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score

from NetworkAnalysisTools.Models import transfer_entropy_matrix, graph_entropy


def coupling_matrix(n_nodes: int, primary: float, strength: float, n_extra: int) -> np.ndarray:
    """A[i, j] = effect of series i on series j (see the module docstring)."""
    if n_nodes < n_extra + 3:
        raise ValueError(f"n_nodes={n_nodes} is too small for n_extra={n_extra} additional targets per series")
    if primary + n_extra * strength >= 1.0:
        raise ValueError(f"non-stationary design: primary + n_extra * strength = {primary + n_extra * strength:.2f} >= 1")
    A = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        A[i, (i + 1) % n_nodes] = primary
        for k in range(2, 2 + n_extra):
            A[i, (i + k) % n_nodes] = strength
    return A


def simulate_window(A: np.ndarray, n_obs: int, rng: np.random.Generator, burn_in: int = 100) -> np.ndarray:
    n_nodes = A.shape[0]
    noise = rng.standard_normal((n_obs + burn_in, n_nodes))
    x = np.zeros_like(noise)
    for t in range(1, n_obs + burn_in):
        x[t] = x[t - 1] @ A + noise[t]
    return x[burn_in:]


def _window_entropy(n_nodes: int, primary: float, strength: float, n_extra: int, n_obs: int, n_surrogates: int,
                    seed: int, edge_filter: str = 'quantile', fdr_q: float = 0.05,
                    pvalue_method: str = 'empirical') -> float:
    """Entropy of the effective transfer-entropy graph of one simulated window."""
    rng = np.random.default_rng(seed)
    x = simulate_window(coupling_matrix(n_nodes, primary, strength, n_extra), n_obs, rng)
    te = transfer_entropy_matrix(pd.DataFrame(x, columns=[f's{i}' for i in range(n_nodes)]),
                                 n_surrogates=n_surrogates, seed=seed, edge_filter=edge_filter, fdr_q=fdr_q,
                                 pvalue_method=pvalue_method).to_numpy()
    return graph_entropy(te, normalise='size')


def _wilson(p: float, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson 95% interval of a proportion estimated on n independent draws."""
    if n <= 0 or not np.isfinite(p):
        return float('nan'), float('nan')
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def rejection_rates(H_normal: np.ndarray, H_candidates: Dict[float, np.ndarray], alpha_levels: Sequence[float],
                    pool_size: int, n_splits: int, rng: np.random.Generator) -> dict:
    """
    The test, repeated over `n_splits` random choices of the benchmark pool. In each split, `pool_size`
    normal-regime entropies form the pool (benchmark mean and critical values); the remaining normal
    entropies are the null candidates (size) and `H_candidates[b]` the stressed candidates (power at
    strength b). Rates are averaged over splits; intervals are Wilson intervals on the number of distinct
    candidate windows.
    """
    H_normal = np.asarray(H_normal, dtype=float)
    H_normal = H_normal[np.isfinite(H_normal)]
    if len(H_normal) <= pool_size + 1:
        raise ValueError("need more normal-regime windows than pool_size")
    alphas = [float(a) for a in alpha_levels]
    rej = {a: {'null': [], **{b: [] for b in H_candidates}} for a in alphas}
    for _ in range(n_splits):
        perm = rng.permutation(len(H_normal))
        pool, held = H_normal[perm[:pool_size]], H_normal[perm[pool_size:]]
        centre = pool.mean()
        for a in alphas:
            crit = np.quantile(pool - centre, 1 - a)
            rej[a]['null'].append(float(np.mean(held - centre > crit)))
            for b, H in H_candidates.items():
                H = H[np.isfinite(H)]
                rej[a][b].append(float(np.mean(H - centre > crit)) if len(H) else float('nan'))
    n_null = len(H_normal) - pool_size
    out = {}
    for a in alphas:
        size = float(np.mean(rej[a]['null']))
        out[a] = {'size': size, 'size_ci': _wilson(size, n_null), 'n_null': int(n_null), 'power': {}}
        for b, H in H_candidates.items():
            p = float(np.nanmean(rej[a][b]))
            n = int(np.isfinite(H).sum())
            out[a]['power'][b] = {'power': p, 'power_ci': _wilson(p, n), 'n': n}
    return out


def run_simulation_study(n_nodes_grid: Sequence[int] = (5, 10, 15, 20, 30),
                         strengths: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
                         primary: float = 0.4, n_extra: int = 2, n_obs: int = 288, n_surrogates: int = 20,
                         n_normal: int = 400, n_stressed: int = 150, pool_size: int = 200, n_splits: int = 200,
                         alpha_levels: Sequence[float] = (0.01, 0.05, 0.1), n_jobs: int = 1, seed: int = 0,
                         edge_filter: str = 'quantile', fdr_q: float = 0.05, pvalue_method: str = 'empirical',
                         verbose: bool = True) -> dict:
    """
    For every network size N: simulate `n_normal` normal-regime windows and `n_stressed` stressed windows
    per strength, estimate their graphs and entropies, and evaluate the test (rejection_rates).

    n_obs = 288 and n_surrogates = 20 are the settings used on the real data (24 hours of 5-minute bars).
    Returns a JSON-serialisable dictionary (see write_simulation_report / plot_simulation).
    """
    strengths = [float(b) for b in strengths]
    results = {'settings': {'n_nodes_grid': [int(n) for n in n_nodes_grid], 'strengths': strengths, 'primary': primary,
                            'n_extra': n_extra, 'n_obs': n_obs, 'n_surrogates': n_surrogates, 'n_normal': n_normal,
                            'n_stressed': n_stressed, 'pool_size': pool_size, 'n_splits': n_splits,
                            'alpha_levels': [float(a) for a in alpha_levels], 'seed': seed,
                            'edge_filter': edge_filter, 'fdr_q': float(fdr_q), 'pvalue_method': pvalue_method},
               'by_n': {}}
    seeds = np.random.SeedSequence(seed)
    for n_nodes in n_nodes_grid:
        jobs = [(0.0, i) for i in range(n_normal)] + [(b, i) for b in strengths for i in range(n_stressed)]
        child = [int(s.generate_state(1)[0]) for s in seeds.spawn(len(jobs))]
        if verbose:
            print(f"[simulation] N={n_nodes}: {len(jobs)} windows of {n_obs} observations ...", flush=True)
        H = Parallel(n_jobs=n_jobs)(delayed(_window_entropy)(int(n_nodes), primary, b, n_extra, n_obs, n_surrogates, s,
                                                             edge_filter, fdr_q, pvalue_method)
                                    for (b, _), s in zip(jobs, child))
        H = np.asarray(H, dtype=float)
        is_b = lambda b: np.array([jb == b for jb, _ in jobs])
        H_normal = H[is_b(0.0)]
        H_cand = {b: H[is_b(b)] for b in strengths}
        rates = rejection_rates(H_normal, H_cand, alpha_levels, pool_size, n_splits, np.random.default_rng(seed + n_nodes))
        entry = {'H_normal_mean': float(np.nanmean(H_normal)), 'H_normal_sd': float(np.nanstd(H_normal)),
                 'n_undefined': int(np.isnan(H).sum()), 'by_alpha': {}, 'by_strength': {}}
        for b in strengths:
            ok_n, ok_s = H_normal[np.isfinite(H_normal)], H_cand[b][np.isfinite(H_cand[b])]
            entry['by_strength'][f'{b:g}'] = {
                'H_mean': float(np.nanmean(H_cand[b])), 'H_sd': float(np.nanstd(H_cand[b])),
                'auc': float(roc_auc_score(np.r_[np.zeros(len(ok_n)), np.ones(len(ok_s))], np.r_[ok_n, ok_s]))}
        for a, r in rates.items():
            entry['by_alpha'][f'{a:g}'] = {'size': r['size'], 'size_ci': list(r['size_ci']), 'n_null': r['n_null'],
                                           'power': {f'{b:g}': {'power': v['power'], 'power_ci': list(v['power_ci']),
                                                                'n': v['n']} for b, v in r['power'].items()}}
        results['by_n'][str(int(n_nodes))] = entry
        if verbose:
            mid = f"{list(alpha_levels)[len(list(alpha_levels)) // 2]:g}"
            print(f"[simulation] N={n_nodes}: mean normal entropy {entry['H_normal_mean']:.3f} "
                  f"(sd {entry['H_normal_sd']:.3f}); at level {mid}: size {entry['by_alpha'][mid]['size']:.3f}, power "
                  + ", ".join(f"b={b}: {v['power']:.2f}" for b, v in entry['by_alpha'][mid]['power'].items()), flush=True)
    return results


def write_simulation_report(results: dict, path: str) -> str:
    """Markdown report of the simulation study."""
    st = results['settings']
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    sizes, alphas, strengths = [str(n) for n in st['n_nodes_grid']], [f'{a:g}' for a in st['alpha_levels']], \
        [f'{b:g}' for b in st['strengths']]
    out = ["# Crash test -- simulation study", "",
           "## Design", "",
           f"- One window is {st['n_obs']} observations of N series from `x_t = x_{{t-1}} A + e_t` with standard normal "
           "innovations; windows are independent.",
           f"- Normal regime: each series drives one other with coefficient {st['primary']:g} (concentrated flow).",
           f"- Stressed regime: each series additionally drives {st['n_extra']} further series with coefficient b "
           "(diffuse flow); b indexes the strength of the departure and b = 0 is the null.",
           f"- Graphs: effective transfer entropy above the noise floor of {st['n_surrogates']} shuffles ("
           + ("each edge against the 95% quantile of its own shuffles" if st.get('edge_filter', 'quantile') == 'quantile'
              else f"{st['edge_filter']} at {st.get('fdr_q', 0.05):g} across the edges of each graph, "
                   f"{st.get('pvalue_method', 'empirical')} p-values")
           + "); entropy normalised by log(N - 1). These are the settings used on the real data.",
           f"- Test: benchmark mean and critical value from a pool of {st['pool_size']} normal-regime windows; "
           f"{st['n_normal'] - st['pool_size']} further normal windows give the size and {st['n_stressed']} stressed "
           f"windows per strength give the power. Rates are averaged over {st['n_splits']} random choices of the pool; "
           "intervals are 95% Wilson intervals on the number of candidate windows.", "",
           "## Entropy by regime", "",
           "| N | normal: mean (sd) | " + " | ".join(f"b={b}: mean (sd)" for b in strengths) + " |",
           "|---|---|" + "---|" * len(strengths)]
    for n in sizes:
        e = results['by_n'][n]
        out.append(f"| {n} | {e['H_normal_mean']:.3f} ({e['H_normal_sd']:.3f}) | "
                   + " | ".join(f"{e['by_strength'][b]['H_mean']:.3f} ({e['by_strength'][b]['H_sd']:.3f})"
                                for b in strengths) + " |")
    out += ["", "## Size (rejection rate on normal-regime windows)", "",
            "| N | " + " | ".join(f"level {a}" for a in alphas) + " |", "|---|" + "---|" * len(alphas)]
    for n in sizes:
        out.append(f"| {n} | " + " | ".join(f"{results['by_n'][n]['by_alpha'][a]['size']:.3f} "
                                             f"{ci(results['by_n'][n]['by_alpha'][a]['size_ci'])}" for a in alphas) + " |")
    for a in alphas:
        out += ["", f"## Power at level {a}", "",
                "| N | " + " | ".join(f"b={b}" for b in strengths) + " |", "|---|" + "---|" * len(strengths)]
        for n in sizes:
            p = results['by_n'][n]['by_alpha'][a]['power']
            out.append(f"| {n} | " + " | ".join(f"{p[b]['power']:.3f} {ci(p[b]['power_ci'])}" for b in strengths) + " |")
    out += ["", "## AUC of the entropy (stressed against normal windows)", "",
            "| N | " + " | ".join(f"b={b}" for b in strengths) + " |", "|---|" + "---|" * len(strengths)]
    for n in sizes:
        out.append(f"| {n} | " + " | ".join(f"{results['by_n'][n]['by_strength'][b]['auc']:.3f}" for b in strengths) + " |")
    undefined = sum(results['by_n'][n]['n_undefined'] for n in sizes)
    out += ["", f"Windows with an undefined entropy (no edge above the noise floor): {undefined}.", "",
            "This study establishes the behaviour of the test on data with a known structure. It does not show that "
            "real crashes make information flow more diffuse.", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write("\n".join(out))
    print(f"[write_simulation_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path


# Strength of the departure is an ordered quantity: one hue, light to dark. The null is neutral grey.
_RAMP = ['#9cc3ee', '#5e9fe0', '#2a78d6', '#1c549b', '#123763']
_INK, _MUTED, _GRID = '#0b0b0b', '#52514e', '#e6e5e0'


def plot_simulation(results: dict, outdir: str) -> List[str]:
    """
    simulation_power.pdf : rejection rate against network size N, one panel per level; the grey dashed line is
                           the size (normal-regime windows) with the nominal level as a thin horizontal line,
                           the blue lines are the power for increasing strength b (light to dark).
    """
    os.makedirs(outdir, exist_ok=True)
    st = results['settings']
    sizes, alphas, strengths = [str(n) for n in st['n_nodes_grid']], [f'{a:g}' for a in st['alpha_levels']], \
        [f'{b:g}' for b in st['strengths']]
    ramp = _RAMP[-len(strengths):] if len(strengths) <= len(_RAMP) else [_RAMP[-1]] * len(strengths)
    err = lambda v, c: dict(type='data', array=[ci[1] - x for x, ci in zip(v, c)],
                            arrayminus=[x - ci[0] for x, ci in zip(v, c)], thickness=1.2, width=4)
    fig = make_subplots(rows=1, cols=len(alphas), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f'\u03b1 = {a}' for a in alphas])
    for c, a in enumerate(alphas, start=1):
        size = [results['by_n'][n]['by_alpha'][a]['size'] for n in sizes]
        fig.add_trace(go.Scatter(x=sizes, y=size, mode='lines+markers', name='b = 0 (size)', legendgroup='null',
                                 showlegend=c == 1, line=dict(color=_MUTED, width=2, dash='dash'),
                                 marker=dict(size=8, symbol='square', color=_MUTED),
                                 error_y={**err(size, [results['by_n'][n]['by_alpha'][a]['size_ci'] for n in sizes]),
                                          'color': _MUTED}), row=1, col=c)
        for colour, b in zip(ramp, strengths):
            p = [results['by_n'][n]['by_alpha'][a]['power'][b]['power'] for n in sizes]
            cis = [results['by_n'][n]['by_alpha'][a]['power'][b]['power_ci'] for n in sizes]
            fig.add_trace(go.Scatter(x=sizes, y=p, mode='lines+markers', name=f'b = {b}', legendgroup=b,
                                     showlegend=c == 1, line=dict(color=colour, width=2),
                                     marker=dict(size=8, color=colour), error_y={**err(p, cis), 'color': colour}),
                          row=1, col=c)
        fig.add_hline(y=float(a), line=dict(color=_INK, width=1), row=1, col=c)
        fig.update_xaxes(type='category', title_text='number of nodes N', row=1, col=c)
    fig.update_yaxes(title_text='rejection rate', range=[-0.02, 1.04], row=1, col=1)
    fig.update_xaxes(showline=True, linecolor=_MUTED, showgrid=False, ticks='outside', tickcolor=_MUTED)
    fig.update_yaxes(showline=False, showgrid=True, gridcolor=_GRID, zeroline=False)
    fig.update_layout(title='Monte Carlo Size and Power of ' + T_HTML + ' as a Function of Network Dimension'
                            '<br><sup>Solid horizontal line: nominal level; b: strength of the diffuse information flow '
                            '(b = 0 is the null)</sup>',
                      width=max(330 * len(alphas) + 90, 900), height=520, paper_bgcolor='white', plot_bgcolor='white',
                      font=dict(color=_INK, size=13), margin=dict(l=70, r=30, t=95, b=60),
                      legend=dict(orientation='h', yanchor='bottom', y=-0.32, x=0))
    path = os.path.join(outdir, 'simulation_power.pdf')
    fig.write_image(path)
    print(f"[plot_simulation] saved {path}")
    return [path]


def save_results(results: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(results, fh, indent=1)
    return path


# ======================================================================================================================
# Graph-level false-positive rate of the edge test (point: multiple testing across the n(n - 1) edges)
# ======================================================================================================================

def _null_window_edges(n_nodes: int, n_obs: int, phi: float, n_surrogates: int, edge_filter: str, fdr_q: float,
                       pvalue_method: str, seed: int, surrogate_block: int = 1) -> int:
    """Number of edges that survive the noise floor on n_nodes INDEPENDENT AR(1) series (no flow is real)."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n_obs + 100, n_nodes))
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    te = transfer_entropy_matrix(pd.DataFrame(x[100:], columns=[f's{i}' for i in range(n_nodes)]),
                                 n_surrogates=n_surrogates, seed=seed, edge_filter=edge_filter, fdr_q=fdr_q,
                                 pvalue_method=pvalue_method, surrogate_block=surrogate_block).to_numpy()
    off = ~np.eye(n_nodes, dtype=bool)
    return int((te[off] > 0).sum())


def null_edge_rates(configs: Sequence[dict], n_nodes: int = 12, n_obs: int = 288, n_windows: int = 200,
                    phis: Sequence[float] = (0.0, 0.5), n_jobs: int = 1, seed: int = 0, verbose: bool = True) -> list:
    """
    Graph-level false positives of the edge test: on windows of `n_nodes` independent series (white noise, and
    AR(1) with coefficient phi, since the real series are persistent), every surviving edge is spurious. For each
    configuration {'n_surrogates', 'edge_filter', 'fdr_q', 'pvalue_method'} reports the mean number of spurious
    edges per graph, the per-edge false-positive rate and the share of graphs with at least one spurious edge
    (the family-wise error rate). The per-edge rule at the 95% quantile should give about 5% of the
    n(n - 1) edges; FDR and Bonferroni should keep the share of graphs with any edge near (or below) their level.
    """
    m = n_nodes * (n_nodes - 1)
    rows = []
    for cfg in configs:
        cfg = {'n_surrogates': 20, 'edge_filter': 'quantile', 'fdr_q': 0.05, 'pvalue_method': 'empirical',
               'surrogate_block': 1, **cfg}
        for phi in phis:
            edges = np.asarray(Parallel(n_jobs=n_jobs)(
                delayed(_null_window_edges)(n_nodes, n_obs, float(phi), int(cfg['n_surrogates']), cfg['edge_filter'],
                                            float(cfg['fdr_q']), cfg['pvalue_method'], seed + i,
                                            int(cfg['surrogate_block']))
                for i in range(n_windows)), dtype=float)
            row = {**cfg, 'phi': float(phi), 'n_nodes': n_nodes, 'n_obs': n_obs, 'n_windows': n_windows,
                   'possible_edges': m, 'mean_edges': float(edges.mean()), 'per_edge_rate': float(edges.mean() / m),
                   'share_graphs_with_edge': float((edges > 0).mean()), 'max_edges': int(edges.max())}
            rows.append(row)
            if verbose:
                print(f"[null_edge_rates] S={cfg['n_surrogates']}, {cfg['edge_filter']}"
                      f"{'' if cfg['edge_filter'] == 'quantile' else ' ' + format(cfg['fdr_q'], 'g')}, "
                      f"{cfg['pvalue_method']}, block {cfg['surrogate_block']}, phi={phi:g}: {row['mean_edges']:.2f} spurious edges per graph of {m} "
                      f"({row['per_edge_rate']:.3%}), {row['share_graphs_with_edge']:.1%} of graphs with any edge",
                      flush=True)
    return rows


def write_null_edge_report(rows: list, path: str) -> str:
    out = ["# Edge test -- false positives on independent series", "",
           f"Each row builds {rows[0]['n_windows']} graphs of {rows[0]['n_nodes']} independent series "
           f"({rows[0]['n_obs']} observations each, AR(1) with coefficient phi), so every surviving edge is spurious. "
           f"A graph has {rows[0]['possible_edges']} possible directed edges.", "",
           "| shuffles | edge test | level | p-values | shuffle block | phi | spurious edges per graph | per-edge rate | "
           "graphs with any edge | most edges in a graph |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        level = '95% quantile' if r['edge_filter'] == 'quantile' else f"{r['fdr_q']:g}"
        out.append(f"| {r['n_surrogates']} | {r['edge_filter']} | {level} | {r['pvalue_method']} | "
                   f"{r.get('surrogate_block', 1)} | {r['phi']:g} | "
                   f"{r['mean_edges']:.2f} | {r['per_edge_rate']:.2%} | {r['share_graphs_with_edge']:.1%} | "
                   f"{r['max_edges']} |")
    out += ["", "With the per-edge rule every edge is screened at 5%, so about 5% of the possible edges survive by "
            "chance. Benjamini-Hochberg controls the expected share of false edges among those kept; when no edge "
            "is real that is the probability of keeping any edge. With empirical p-values the smallest attainable "
            "p-value is 1 / (shuffles + 1), which limits how many edges FDR or Bonferroni can ever keep. A shuffle block "
            "above 1 permutes blocks of consecutive observations of the source, which keeps its persistence within "
            "a block.", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(out))
    print(f"[write_null_edge_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path
