"""
AblationLadder.py

Runs the ablation ladder comparing 6 representations/statistics, each asking a different
diagnostic question about where (if anywhere) pre-crash signal lives in the pipeline:

    Representation              Statistic              Diagnostic
    ---------------------------------------------------------------------------------------
    True TE graph                H(G)                  Does the entropy of the REALISED next-step
                                                         TE graph distinguish pre-crash states?
                                                         (oracle row: uses the realised graph,
                                                         not a forecast)
    Predicted TE graph           H(G_hat)               Does the TGNN's graph forecast carry it?
                                                         (the TGNN's own graph_decoder, trained
                                                         with KL against the realised TE graph)
    Embedding graph               H(G_emb)              Does embedding geometry ALONE (no
                                                         supervision to real TE) contain the
                                                         signal? (positive cosine similarity of
                                                         predicted node states)
    TGNN classification output   P(pre-crash)           Baseline predictive signal from the
                                                         classification head
    Embedding distance           d(z_t, z_N)            Does the sequence embedding move away
                                                         from the normal-regime centroid?
    Graph entropy difference     H(G_hat) - H^N         The full proposed PreCrash statistic

For each row: AUC against the classification label (crash at the next step, C_{t+1};
alpha-independent), and power at each forecast horizon (in STEPS of the intraday grid, see
NetworkModel.horizon_targets) PER SIGNIFICANCE LEVEL, using each statistic's own distribution
on eligible non-crash-ahead windows as the null, so all 6 rows are compared on an equal
footing. (This self-calibrated null is for comparing rows only; the PreCrash test itself uses
F_0 from held-out validation windows -- see StatisticalValidation.py.)

Note: the last row equals the second minus a constant (H_bar^N), so the two have identical
AUC and power by construction.

Previously this module called NetworkModel.compute_ablation_statistics, Models.TEDecoder and
Models.train_te_decoder, none of which existed. compute_ablation_statistics now exists, and
the separately trained TE decoder is no longer needed (the `te_decoder` argument is accepted
and ignored for backward compatibility).
"""

import os
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score


ROW_NAMES = ['H_true_te', 'H_predicted_te', 'H_embedding', 'P_precrash', 'd_embedding', 'T_precrash']
ROW_LABELS = {
    'H_true_te': 'True TE graph: H(G)',
    'H_predicted_te': 'Predicted TE graph: H(G_hat)',
    'H_embedding': 'Embedding graph: H(G_emb)',
    'P_precrash': 'TGNN classification: P(pre-crash)',
    'd_embedding': 'Embedding distance: d(z_t, z_N)',
    'T_precrash': 'Crash statistic: H(G_hat) - H^N',
}


def compute_horizon_power(statistic: np.ndarray, horizon_targets: Dict[int, dict], alpha_level: float = 0.05,
                          higher_is_more_crash_like: bool = True) -> dict:
    """
    Power at each horizon k (steps), using the statistic's OWN distribution on eligible windows
    with no crash at step t + k as the null -- a consistent, self-calibrating criterion across
    differently scaled statistics.
    """
    results = {}
    for k, tgt in horizon_targets.items():
        ok = tgt['eligible'] & np.isfinite(statistic)
        pre_crash_vals = statistic[ok & (tgt['y'] == 1)]
        normal_vals = statistic[ok & (tgt['y'] == 0)]
        if len(pre_crash_vals) < 2 or len(normal_vals) < 2:
            results[k] = {'warning': 'insufficient windows at this horizon'}
            continue
        q = 1 - alpha_level if higher_is_more_crash_like else alpha_level
        c_crit = float(np.quantile(normal_vals, q))
        power = float(np.mean(pre_crash_vals > c_crit)) if higher_is_more_crash_like \
            else float(np.mean(pre_crash_vals < c_crit))
        results[k] = {'power': power, 'n_pre_crash': int(len(pre_crash_vals)), 'n_normal': int(len(normal_vals))}
    return results


def run_ablation_ladder(network_model_obj, loader, network_table=None, te_decoder=None,
                        horizons_steps: Tuple[int, ...] = (1, 2, 3),
                        n_samples: int = 30, mc_dropout_p: Optional[float] = None,
                        alpha_level: Union[float, Sequence[float]] = 0.05, verbose: bool = True) -> dict:
    """
    Computes all 6 statistics for every window in `loader` (shuffle=False), then reports AUC
    against the classification label and horizon power per alpha level.

    Requires fit_precrash_reference_graphs(); the embedding centroid is fitted on demand.
    `network_table` and `te_decoder` are accepted for backward compatibility and ignored.
    """
    alpha_levels = (alpha_level,) if isinstance(alpha_level, (int, float)) else tuple(alpha_level)
    if verbose:
        print(f"[ablation ladder] computing all 6 statistics ... (alpha in {alpha_levels})")
    out = network_model_obj.compute_ablation_statistics(loader, n_samples=n_samples, mc_dropout_p=mc_dropout_p)
    labels = out['labels']
    targets = network_model_obj.horizon_targets(loader, horizons_steps)

    # All rows oriented "higher = more crash-like" (entropy-increase hypothesis; see
    # Models.precrash_statistic). AUC < 0.5 therefore means the effect runs the other way.
    direction = {row: True for row in ROW_NAMES}

    report = {}
    for row in ROW_NAMES:
        vals = np.asarray(out[row], dtype=float)
        valid = np.isfinite(vals)
        n_nan = int((~valid).sum())
        n_classes_valid = len(np.unique(labels[valid])) if valid.sum() > 0 else 0
        if valid.sum() < 2 or n_classes_valid < 2:
            reason = "all/nearly-all NaN" if valid.sum() < 2 else \
                f"only {n_classes_valid} class(es) present among valid (non-NaN) values"
            if verbose:
                print(f"  [diag] {row}: EXCLUDED -- {reason}")
            report[row] = {'auc': float('nan'), 'horizons': {a: {} for a in alpha_levels}, 'n_nan': n_nan}
            continue
        score = vals if direction[row] else -vals
        auc = float(roc_auc_score(labels[valid], score[valid]))
        horizons = {a: compute_horizon_power(vals, targets, alpha_level=a, higher_is_more_crash_like=direction[row])
                    for a in alpha_levels}
        report[row] = {'auc': auc, 'horizons': horizons, 'n_nan': n_nan}
        if verbose:
            print(f"  {ROW_LABELS[row]:45s} AUC={auc:.3f}  (NaN: {n_nan}/{len(vals)})")
    return report


def print_ablation_summary(report: dict) -> None:
    print("\n" + "=" * 100 + "\nABLATION LADDER -- SUMMARY\n" + "=" * 100)
    for row in ROW_NAMES:
        r = report[row]
        print(f"\n{ROW_LABELS[row]}")
        print(f"  AUC vs label = {r['auc']:.3f}" + (f"  (NaN: {r.get('n_nan', 0)})" if r.get('n_nan') else ""))
        for alpha_level, horizons in r.get('horizons', {}).items():
            print(f"  alpha={alpha_level}:")
            for k, hr in horizons.items():
                if 'warning' in hr:
                    print(f"    [t+{k}] {hr['warning']}")
                else:
                    print(f"    [t+{k}] power={hr['power']:.3f} (n_pre_crash={hr['n_pre_crash']})")
    print("=" * 100)


def plot_ablation_ladder(report: dict, outdir: str = './figures') -> Dict[str, go.Figure]:
    """outdir is resolved relative to the CALLER's cwd -- pass an absolute path if unsure."""
    os.makedirs(outdir, exist_ok=True)
    figs = {}
    names = [ROW_LABELS[r] for r in ROW_NAMES]
    aucs = [report[r]['auc'] for r in ROW_NAMES]
    fig = go.Figure(go.Bar(x=names, y=aucs, marker=dict(color='#636EFA')))
    fig.add_hline(y=0.5, line=dict(color='black', dash='dash'), annotation=dict(text='chance'))
    fig.update_layout(title='Out-of-Sample Discriminatory Power (AUC) Across Graph Representations (Ablation Analysis)',
                      yaxis=dict(title='AUC', range=[0, 1]), xaxis=dict(tickangle=-30),
                      width=900, height=500, paper_bgcolor='white', plot_bgcolor='white', margin=dict(b=180))
    fig.write_image(f'{outdir}/ablation_auc.pdf')
    figs['auc'] = fig
    print(f"[plot_ablation_ladder] saved 1 figures to {outdir}/")
    return figs