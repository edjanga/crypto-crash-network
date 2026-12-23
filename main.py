import argparse
import functools
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
from NetworkAnalysisTools.Models import NetworkModel, evaluate, chronological_split, walk_forward_split, graph_entropy
from config import DEVICE, N_EPOCHS
from NetworkAnalysisTools.StatisticalValidation import run_full_precrash_validation, print_precrash_summary, \
    plot_all as plot_precrash, plot_full_validation_report, plot_null_diagnostics, statistic_for_block, \
    assess_size, assess_power, calibration_curve, false_alarm_runs, MIN_POOL
from NetworkAnalysisTools.IncrementalPredictiveValue import compute_spectral_radius_per_window, \
    compute_network_controls_per_window, run_incremental_value_analysis, _bootstrap_auc_brier_diff, \
    MODEL_LABELS, INCREMENTS, NETWORK_COMPETITORS, TE_SUMMARIES, OTHER_NETWORKS, adjust_pvalues, \
    print_incremental_summary, plot_incremental_value
from NetworkAnalysisTools.EconomicValue import run_economic_value
from data_centre.DataProcessing import DataReader
from NetworkAnalysisTools.LatexTables import export_latex, sensitivity_to_latex, size_table_to_latex
from NetworkAnalysisTools.DisplayNames import display, display_increment, T_HTML, RHO_HTML, T_TEXT, RHO_TEXT
from NetworkAnalysisTools.SimulationStudy import run_simulation_study, write_simulation_report, plot_simulation, \
    save_results as save_simulation_results, null_edge_rates, write_null_edge_report


def baseline_check(dataset, val_frac: float, test_frac: float, embargo: int = 0, split=None) -> dict:
    """Flattens each sample's final-timestep node features (ignoring graph structure and
    temporal sequence entirely) and fits plain logistic regression, chronologically split
    with the SAME val_frac/test_frac boundaries AND purge gap used for the TGNN, so these
    numbers are comparable to the model's own val/test metrics. If this can't beat AUC=0.5
    either, the problem is upstream of the TGNN architecture -- in the features or labels."""
    X, y = [], []
    for i in range(len(dataset)):
        window, target = dataset[i]
        X.append(window[-1].node_features.flatten().numpy())
        y.append(target.item())
    X, y = np.array(X), np.array(y)
    train_idx, val_idx, test_idx = split or chronological_split(len(X), val_frac, test_frac, embargo=embargo)
    print(f"\n[Baseline Check] n={len(X)} samples, {X.shape[1]} flattened features per sample "
          f"(purge gap {embargo})")
    out = {}
    if len(np.unique(y[train_idx])) < 2:
        print("[Baseline Check] single class in the training block -- skipping.")
        return out
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X[train_idx], y[train_idx])
    for name, idx in [('val', val_idx), ('test', test_idx)]:
        if not idx:
            continue
        y_true, y_prob = y[idx], clf.predict_proba(X[idx])[:, 1]
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float('nan')
        out[name] = auc
        print(f"[Baseline Check] {name}: n={len(idx)}, positives={int(y_true.sum())}, AUC={auc:.3f}")
    return out


def feature_separation_check(dataset, n_examples: int = 3) -> None:
    """Quick eyeball check: are node features even statistically different between
    crash and non-crash windows, before any model touches them?"""
    print(f"\n[Feature Separation Check]")
    pos_idx = [i for i in range(len(dataset)) if dataset.labels[i + dataset.L] == 1][:n_examples]
    neg_idx = [i for i in range(len(dataset)) if dataset.labels[i + dataset.L] == 0][:n_examples]
    if not pos_idx:
        print("[Feature Separation Check] WARNING: no crash-labeled samples found in dataset.")
        return
    for label, idxs in [('crash', pos_idx), ('non-crash', neg_idx)]:
        for i in idxs:
            window, target = dataset[i]
            feat = window[-1].node_features
            print(f"  [{label}] sample {i}: mean={feat.mean():.4f} std={feat.std():.4f} "
                  f"min={feat.min():.4f} max={feat.max():.4f}")


def _plot_test_evaluation(network_model_obj, test_metrics, y_prob_test, y_true_test, figures_dir):
    y_pred_test = (y_prob_test >= test_metrics['threshold']).astype(int)
    cm = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1])
    cm_labels = ['No market crash (0)', 'Market crash (1)']
    cm_fig = go.Figure(data=go.Heatmap(z=cm, x=cm_labels, y=cm_labels, colorscale='Blues', zmin=0,
                                       text=cm, texttemplate='%{text}', textfont=dict(size=18),
                                       hovertemplate='True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
                                       showscale=True, colorbar=dict(title='Count')))
    cm_fig.update_layout(
        title=dict(text='Out-of-Sample Confusion Matrix<br>of the TGNN Crash Classifier '
                        f'(Decision Threshold = {test_metrics["threshold"]:.2f})',
                   x=0.5, xanchor='center'), xaxis=dict(title='Predicted label', side='bottom'),
        yaxis=dict(title='True label', autorange='reversed'),
        width=560, height=500, margin=dict(t=100), paper_bgcolor='white', plot_bgcolor='white')
    cm_fig.write_image(os.path.join(figures_dir, 'test_confusion_matrix.pdf'), format='pdf')
    if len(np.unique(y_true_test)) > 1:
        fpr, tpr, _ = roc_curve(y_true_test, y_prob_test)
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"ROC (AUC={test_metrics['auc']: .4f})",
                                     line=dict(color='#636EFA', width=3)))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Chance',
                                     line=dict(color='rgba(0,0,0,0.4)', width=1.5, dash='dash'), hoverinfo='skip'))
        roc_fig.update_layout(
            title=dict(text='Out-of-Sample Receiver Operating Characteristic Curve<br>of the TGNN Crash Classifier',
                       x=0.5, xanchor='center'),
            xaxis=dict(title='False Positive Rate', range=[0, 1], showgrid=False, showline=True, linecolor='black'),
            yaxis=dict(title='True Positive Rate', range=[0, 1], showgrid=False, showline=True, linecolor='black'),
            width=600, height=540, margin=dict(t=100), paper_bgcolor='white', plot_bgcolor='white',
            legend=dict(x=0.6, y=0.08, xanchor='left', yanchor='bottom'))
        roc_fig.write_image(os.path.join(figures_dir, 'test_roc_curve.pdf'), format='pdf')


def prepare_crash_labels(crash_labels: pd.Series, network_table: pd.DataFrame, verbose: bool = True) -> pd.Series:
    """
    Puts the crash flag on the pipeline's time grid and checks that it can define a one-step
    label. Returns a float 0/1 Series indexed by timestamp, sorted, without duplicates, in the
    same time zone as `network_table`.

    Raises if the flag is not intraday (fewer than half of the network_table bars have a flag)
    or if it contains anything other than 0 / 1; warns when crash episodes are scarce, since
    every episode contributes a single onset window at the one-step horizon.
    """
    labels = pd.Series(crash_labels).copy()
    if not isinstance(labels.index, pd.DatetimeIndex):
        labels.index = pd.to_datetime(labels.index)
    grid = network_table.index
    if grid.tz is not None:
        labels.index = \
            labels.index.tz_localize(grid.tz) if labels.index.tz is None else labels.index.tz_convert(grid.tz)
    elif labels.index.tz is not None:
        labels.index = labels.index.tz_convert('UTC').tz_localize(None)
    labels = labels[~labels.index.duplicated(keep='last')].sort_index().astype(float)
    n_missing = int(labels.isna().sum())
    labels = labels.dropna()
    values = set(np.unique(labels.to_numpy()))
    if not values <= {0.0, 1.0}:
        raise ValueError(f"crash labels must be 0/1 flags; found values {sorted(values)[:6]}")
    coverage = float(grid.isin(labels.index).mean())
    if coverage < 0.5:
        raise ValueError(
            f"The crash flag is not on the network_table grid: only {coverage:.0%} of its {len(grid)} bars have a "
            f"flag ({len(labels)} flags, spacing {labels.index.to_series().diff().median()}, bar spacing "
            f"{grid.to_series().diff().median()}). The pipeline needs one flag per bar; check that DataReader was "
            f"built with the same --freq as the network table.")
    on_grid = labels.reindex(grid).dropna()
    onsets = int(((on_grid.to_numpy()[1:] == 1) & (on_grid.to_numpy()[:-1] == 0)).sum())
    if verbose:
        print(f"[crash labels] {len(labels)} flags from {labels.index[0]} to {labels.index[-1]}; "
              f"{coverage:.1%} of the {len(grid)} network bars have a flag"
              + (f"; dropped {n_missing} missing flags" if n_missing else "")
              + f"; crash share {on_grid.mean():.2%}; {onsets} crash episodes (onsets)")
    if on_grid.nunique() < 2:
        raise ValueError("The crash flag is constant over the sample -- there is nothing to test. "
                         "Check --crash_share and the date range.")
    if onsets < 20:
        print(f"[crash labels] WARNING: only {onsets} crash episodes in the whole sample. Each contributes one onset "
              f"window at t+1, split across train / validation / test, so power and the incremental-value test "
              f"will be estimated on very few windows. Consider a longer date range or a larger --crash_share.")
    return labels


def edge_filter_text(settings: dict) -> str:
    """How the edges of a graph were declared significant, for the reports ('' for the original rule)."""
    f = settings.get('te_edge_filter', 'quantile')
    if f == 'quantile':
        return '; each edge is kept when it exceeds the 95% quantile of its own shuffles'
    name = 'Benjamini-Hochberg false-discovery rate' if f == 'fdr' else 'Bonferroni family-wise error rate'
    return (f"; edges are kept by a {name} of {settings.get('te_fdr_q', 0.05):g} across the edges of each graph "
            f"({settings.get('te_pvalue_method', 'empirical')} surrogate p-values)")


def write_precrash_report(results: dict, path: str) -> str:
    """Writes the six validation checks of the Crash test to a Markdown file and returns its path."""
    rep, inc = results['precrash_report'], results.get('incremental_report')
    st, fc = rep['settings'], rep.get('forecast_content')
    g = fc['graph'] if fc else None
    T, labels = rep['statistic']['T_mc_mean'], rep['statistic']['labels']
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    out = ["# Crash test -- validation report", "",
           "## Definition", "",
           ("- Statistic: `𝒯_t = H(G_t) - H_bar^N`, with `G_t` the information-flow graph observed at t (estimated "
            "on bars strictly before t) and `H_bar^N` the mean of that entropy over normal windows. No model enters "
            "the statistic; it is tested against the crash state one step later."
            if st.get('statistic_source') == 'observed' else
            "- Statistic: `𝒯_t = H(G_hat_{t+1}) - H_bar^N`, with `G_hat_{t+1}` the one-step-ahead forecast of the "
            "information-flow graph and `H_bar^N` the mean forecast entropy over normal windows."),
           "- Graph entropy H is computed on " + ("every edge." if not st.get('entropy_top_k') else
                                                 f"each node's top {st['entropy_top_k']} outgoing edges."),
           f"- Graphs: one per {st.get('graph_freq') or 'bar'}, each estimated on the {st.get('window_bars')} bars "
           "before it; " + (
               f"edges are effective transfer entropy above the noise floor of {st['te_surrogates']} shuffles of the "
               "source series (other edges are zero), and a node's entropy is normalised by log(n - 1)"
               + edge_filter_text(st) + "."
               if st.get('te_surrogates') else "edges are raw transfer entropy (every pair has an edge)."),
           "- H0: the state at t belongs to the normal regime (`T_t ~ F_0`). H1: `T_t` is stochastically larger.",
           "- Decision: reject at level alpha when `T_t > F_0^{-1}(1 - alpha)`.",
           "- Benchmark (`H_bar^N` and `F_0`): " + (
               "fixed -- the normal windows of the validation block." if st.get('benchmark_window') is None else
               f"rolling -- the normal windows among the {st['benchmark_window']} windows before t "
               f"(validation block, then the test block as it unfolds; nothing from t onwards)."),
           "- A step t is normal when no crash is flagged at the next step (`C_{t+1} = 0`).", "",
           "## Sample", "",
           f"- Mean `H_bar^N` = {rep['H_normal']:.4f}; benchmark pool of {int(np.nanmean(rep['benchmark']['pool_size']))} "
           f"normal windows on average; sd of H over the {len(rep['empirical_null'])} normal validation windows "
           f"{np.std(rep['empirical_null']):.5f}.",
           f"- Evaluated on {len(T)} test windows: {int(np.sum(labels == 0))} normal, {int(np.sum(labels == 1))} "
           f"pre-crash (crash at the next step).",
           ("- Size intervals" if not fc else f"- Inference: {st['n_samples']} MC-dropout passes, dropout p = "
            f"{'as trained' if st['mc_dropout_p'] is None else st['mc_dropout_p']}. Size intervals") + " are 95% "
           f"moving-block bootstrap intervals (block length {st['block_len']} windows); power intervals resample "
           f"whole crash episodes.", "",
           "## 1. Size (normal test windows)", "",
           "| alpha | mean critical value | empirical size | 95% CI | alpha inside CI |", "|---|---|---|---|---|"]
    for a, r in rep['size'].items():
        out.append(f"| {a:g} | {r['critical_value']:+.5f} | n/a | n/a | n/a |" if 'warning' in r else
                   f"| {a:g} | {r['critical_value']:+.5f} | {r['size']:.3f} | {ci(r['size_ci'])} | "
                   f"{'yes' if r['alpha_in_ci'] else 'NO'} |")
    cal = calibration_curve(rep['benchmark']['p_value'], labels, block_len=int(st.get('block_len') or 1), n_boot=200)
    if cal['grid']:
        out += ["", f"Calibration on {cal['n']} normal windows: rejection rate (p-value at most the level) against the "
                "nominal level -- " + ", ".join(f"{r['alpha']:g}: {r['size']:.3f}" for r in cal['grid'])
                + f"; Kolmogorov-Smirnov distance of the p-values from uniform {cal['ks']:.3f}."]
    out += ["", "## 2. Power by horizon (crash onset k steps ahead, last observed step normal)", "",
            "| alpha | horizon | power | 95% CI | false-positive rate | pre-crash windows | crash episodes | "
            "normal windows |", "|---|---|---|---|---|---|---|---|"]
    for a, by_k in rep['power']['by_alpha'].items():
        for k, r in by_k.items():
            out.append(f"| {a:g} | t+{k} | n/a | n/a | n/a | {r['warning']} | | |" if 'warning' in r else
                       f"| {a:g} | t+{k} | {r['power']:.3f} | {ci(r['power_ci'])} | {r['false_positive_rate']:.3f} | "
                       f"{r['n_pre_crash']} | {r['n_episodes']} | {r['n_normal']} |")
    out += ["", "AUC of 𝒯 (threshold-free): " + ", ".join(f"t+{k}: {v:.3f}" for k, v in rep['power']['auc'].items())]
    if fc:
        out += ["",
                "## 3. Forecast content", "",
                f"- Total-variation distance to the realised next graph: model {g['tv_model']:.4f}, persistence "
                f"{g['tv_persist']:.4f}, climatology {g['tv_clim']:.4f}.",
                f"- Skill versus persistence (1 - TV_model / TV_persistence; positive = better than repeating the "
                f"last observed graph, 0 = no better): {g['skill_vs_persistence']:+.3f}.",
                f"- Correlation of forecast entropy with realised next-step entropy: model {g['entropy_corr_model']:.3f}, "
                f"persistence {g['entropy_corr_persist']:.3f}.",
                (f"- Correlation between T and the same statistic built on the model's forecast graph: "
                 if fc.get('comparison_source') == 'forecast' else
                 f"- Correlation between T and the same statistic built on the persistence forecast: ")
                + f"{fc['corr_T_vs_persistence_statistic']:.3f}.", "",
                ("| horizon | AUC of 𝒯 (observed graph) | AUC of the statistic on the model forecast |"
                 if fc.get('comparison_source') == 'forecast' else
                 "| horizon | AUC of 𝒯 (forecast) | AUC of 𝒯 (persistence) |"), "|---|---|---|"]
        out += [f"| t+{k} | {rep['power']['auc'][k]:.3f} | {v:.3f} |" for k, v in fc['persistence_statistic']['auc'].items()]
    out += ["", "## 4. Incremental value over the correlation spectral radius", ""]
    if not inc:
        out.append("Not run.")
    else:
        controls = next((r['controls'] for r in inc.values() if 'controls' in r), [])
        out += [f"Logistic models fitted on the training and validation blocks, scored on the whole test block. "
                f"Controls: {', '.join(controls) if controls else 'none'}.", "",
                "Out-of-sample AUC of the seven models built from the statistic 𝒯, the spectral radius ρ and the "
                "market's current drawdown (each alone, every pair, all three):", "",
                "PLACEHOLDER_FOLD_HEADER"]
        f = lambda x, key, fmt: format(x[key], fmt) if x else 'n/a'
        ok = {k: r for k, r in inc.items() if 'warning' not in r}
        models = [m for m in MODEL_LABELS if any(r['auc'].get(m) is not None for r in ok.values())]
        gains = [i for i in INCREMENTS if any((r.get('increments') or {}).get(f'{i[0]} | {i[1]}') for r in ok.values())]
        out[-1:] = ["| horizon | " + " | ".join(display(MODEL_LABELS[m], html=False) for m in models) + " | scored on (onsets) |",
                    "|---|" + "---|" * (len(models) + 1)]
        for k, r in inc.items():
            if 'warning' in r:
                out.append(f"| t+{k} | {r['warning']} |" + " |" * len(models))
                continue
            out.append(f"| t+{k} | " + " | ".join('n/a' if r['auc'].get(m) is None else f"{r['auc'][m]:.3f}"
                                                   for m in models) + f" | {r['n_test']} ({r['n_pos_test']}) |")
        out += ["", "Gain in AUC from adding one variable to a model that does not contain it (p-value in brackets). "
                "The primary tests are 𝒯 added to the current drawdown (the variable the crash state is defined "
                "from) and 𝒯 added to ρ.", "",
                "| horizon | " + " | ".join(display_increment(added, given, html=False) for added, given, _, _ in gains) + " |",
                "|---|" + "---|" * len(gains)]
        for k, r in ok.items():
            cells = []
            for added, given, _, _ in gains:
                d = (r.get('increments') or {}).get(f'{added} | {given}')
                cells.append(f"{d['mean_delta_auc']:+.3f} ({d['p_value_auc']:.3f})" if d else 'n/a')
            out.append(f"| t+{k} | " + " | ".join(cells) + " |")
        out += ["", "Further details per horizon: " + "; ".join(
            f"t+{k}: coefficient on 𝒯 {r['coef_combined']['T']:+.3f}, 𝒯 added to ρ + all controls "
            f"{f(r['incremental_H_given_rho_and_controls'], 'mean_delta_auc', '+.3f')} "
            f"(p {f(r['incremental_H_given_rho_and_controls'], 'p_value_auc', '.3f')}), fitted on {r['n_fit']} windows "
            f"({r['n_pos_fit']} onsets)" for k, r in ok.items() if r.get('coef_combined')) + ".",
                "", "p-values are one-sided paired block-bootstrap p-values for H0: the added variable brings no "
                "out-of-sample AUC. The coefficient on T is standardised, from the rho + T model; a negative value "
                "means T is used in the opposite direction to H1. \"Drawdown\" is the current scaled drawdown, the "
                "variable the crash state is defined from; \"volatility\" is the standard deviation of the index "
                "returns over the preceding day; \"all controls\" adds density and total edge weight, which are "
                "computed from the same graph as T, and the volatility when it is supplied."]
    if 'robustness' in rep:
      out += ["", "## 5. Robustness to inference settings", "",
            "Size / power at t+" + str(rep['robustness'][0]['horizon']) + " per alpha; the benchmark is re-estimated in every cell.", "",
            "| dropout p | MC passes | " + " | ".join(f"alpha={a:g}" for a in st['alpha_levels']) + " |",
            "|---|---|" + "---|" * len(st['alpha_levels'])]
    for c in rep.get('robustness', ()):
        out.append(f"| {'as trained' if c['mc_dropout_p'] is None else c['mc_dropout_p']} | {c['n_samples']} | "
                   + " | ".join(f"{v['size']:.3f} / {v['power']:.3f}" for v in c['by_alpha'].values()) + " |")
    out += ["", "MC convergence (sd of the mean of T across 5 repeats): "
            + ", ".join(f"M={M}: {r['T_std_across_repeats']:.6f}" for M, r in rep['mc_convergence'].items()), ""] \
        if 'mc_convergence' in rep else [""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write("\n".join(out))
    print(f"[write_precrash_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path


def run_pipeline(network_table: pd.DataFrame, crash_labels: pd.Series, intraday_period: int,
                 start_date: str, end_date: str, L: int = 24, cpu_count: int = 2,
                 val_frac: float = 0.2, test_frac: float = 0.3, n_epochs: int = N_EPOCHS, lr: float = 1e-4,
                 batch_size: int = 32, top_k_edges_per_node: int = 5, label_horizon_steps: int = 1,
                 horizons_steps=(1, 2, 3), alpha_levels=(0.01, 0.05, 0.1), mc_samples: int = 30, mc_dropout_p=None,
                 validation_kwargs: dict = None, n_bootstrap: int = 1000,
                 make_plots: bool = True, figures_dir: str = None, network_model_obj: NetworkModel = None,
                 glasso_cache_path: str = 'auto', entropy_top_k: int = 10, benchmark_window: int = None,
                 benchmark_exclusion: int = 0, onset_calm: pd.Series = None, use_tgnn: bool = True,
                 crash_state: pd.DataFrame = None, split=None, window_bars: int = None, graph_freq: str = None,
                 te_surrogates: int = 0, te_edge_filter: str = 'quantile', te_fdr_q: float = 0.05,
                 te_pvalue_method: str = 'empirical', te_cache_path: str = None, te_lag: int = 1,
                 te_surrogate_block: int = 1, tgnn_grid=None, tgnn_seeds: int = 1, statistic_source: str = 'forecast', verbose: bool = True) -> dict:
    """
    Full analysis of the Crash test

        T_t = H(G_hat_{t+1}) - H_bar^N,   reject "normal regime" when T_t > F_0^{-1}(1 - alpha),

    on an already-built network_table (wide: columns = (underlying, feature) MultiIndex, index =
    timestamps at `freq`) and an INTRADAY crash-label series on the same time grid (one 0/1
    flag per bar; the label of a window is the flag one step after its last input). Returns
    every intermediate result so it can be inspected or tested, and writes the validation
    report to <figures_dir>/precrash_report.md.

    Split roles: train block -> fit the forecast model; validation block -> select the model and start
    the benchmark (H_bar^N, F_0); test block -> size, power and every other reported number. The
    incremental-value models are fitted on train + validation and scored on the whole test block.

    entropy_top_k: graph entropy is computed on each node's top-k outgoing edges (None / 0 = every edge).
    benchmark_window: None = fixed benchmark (H_bar^N and F_0 estimated once on the validation block);
    R = rolling benchmark over the R windows before each test window (absorbs drift in the entropy level).
    crash_state: optional DataFrame indexed by timestamp whose columns are observable at that timestamp
    (e.g. the current scaled drawdown); each column is added as a control in the incremental-value test,
    so T has to add information beyond how close the market already is to the crash threshold.
    glasso_cache_path: where the GLASSO fits are saved and reloaded ('auto' = <figures_dir>/glasso_fits.pkl,
    None = no cache). On a rerun with the same data the GLASSO step is skipped.
    window_bars / graph_freq / te_surrogates: how the graphs are built (see NetworkModel.train): number of
    bars each graph is estimated on (None = L * intraday_period), spacing of the graphs when network_table is
    on a finer grid (None = one graph per bar), and number of shuffles of the transfer-entropy noise floor
    (0 = raw transfer entropy, every edge kept).
    te_edge_filter / te_fdr_q / te_pvalue_method: which edges survive the noise floor ('quantile' = each edge against
    its own shuffles; 'fdr' = Benjamini-Hochberg across the edges of each graph; 'bonferroni'); te_cache_path: file
    in which the transfer-entropy graphs are saved and reused (see NetworkModel.train).
    statistic_source: 'forecast' -> T_t = H(G_hat_{t+1}) - H_bar^N (entropy of the model's forecast graph);
    'observed' -> T_t = H(G_t) - H_bar^N (entropy of the graph observed at t; the model's forecast is then
    reported as the comparison in the forecast-content check).
    split: optional callable (n_samples, embargo) -> (train_idx, val_idx, test_idx) replacing the single
    chronological split (see run_walk_forward).
    benchmark_exclusion: normal windows within this many windows after a crash window never enter the reference set
    of the benchmark (see StatisticalValidation.normal_benchmark); 0 = none.
    onset_calm: optional boolean Series on the label grid; when given, a window counts towards power and the
    incremental-value test (is "eligible") only if the market was calm at its last input as well as normal -- e.g.
    the scaled drawdown above -c * kappa (see build_inputs, --onset_max_drawdown). This removes the onsets that the
    current drawdown predicts mechanically (the market already close to the crash threshold).
    use_tgnn: False leaves the TGNN's crash probability out of the incremental-value test (the network is still
    trained, since it defines the samples; pass few epochs to save time).
    Pass `network_model_obj` with `_fitted_windows` already populated to skip the GLASSO step.
    """
    figures_dir = figures_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    results = {}
    if glasso_cache_path == 'auto':
        glasso_cache_path = os.path.join(figures_dir, 'glasso_fits.pkl')
    network_model_obj = network_model_obj or NetworkModel(start_date=start_date, end_date=end_date)
    network_model_obj.statistic_source = statistic_source
    network_model_obj.train(network_table=network_table, crash_labels=crash_labels,
                            L=L, cpu_count=cpu_count, top_k_edges_per_node=top_k_edges_per_node, te_lag=te_lag,
                            val_frac=val_frac, test_frac=test_frac, batch_size=batch_size,
                            n_epochs=n_epochs, lr=lr, weight_decay=1e-4,
                            graph_forecast_weight=1.0, graph_forecast_warmup_epochs=10,
                            label_horizon_steps=label_horizon_steps, intraday_period=intraday_period,
                            glasso_cache_path=glasso_cache_path, entropy_top_k=entropy_top_k or None,
                            split=split, window_bars=window_bars, graph_freq=graph_freq,
                            te_surrogates=te_surrogates, te_edge_filter=te_edge_filter, te_fdr_q=te_fdr_q,
                            te_pvalue_method=te_pvalue_method, te_cache_path=te_cache_path, verbose=verbose,
                            te_surrogate_block=te_surrogate_block, tgnn_grid=tgnn_grid, tgnn_seeds=tgnn_seeds,
                            # with the observed statistic the network's role is its crash probability, so the epoch
                            # kept is the one with the best validation AUC of the classification head
                            selection_metric='auc' if statistic_source == 'observed' else 'graph')
    network_model_obj.onset_calm = onset_calm
    results['model'] = network_model_obj
    ####################################################################################################################
    ############              DIAGNOSTIC: isolate model-vs-upstream-data failure modes              #####################
    ####################################################################################################################
    results['baseline'] = baseline_check(network_model_obj.tgnn_dataset, val_frac=val_frac, test_frac=test_frac,
                                         embargo=network_model_obj.tgnn_embargo,
                                         split=(network_model_obj.tgnn_train_indices,
                                                network_model_obj.tgnn_val_indices,
                                                network_model_obj.tgnn_test_indices))
    feature_separation_check(network_model_obj.tgnn_dataset)
    ####################################################################################################################
    ############                        MODEL PERFORMANCE EVALUATION                                ####################
    ####################################################################################################################
    os.makedirs(figures_dir, exist_ok=True)
    if network_model_obj.tgnn_test_loader is None:
        print("[Test Evaluation] No test set available (test_frac produced 0 samples) -- skipping.")
        return results
    test_loader = network_model_obj.tgnn_test_loader
    test_metrics, y_prob_test, y_true_test = evaluate(model=network_model_obj.tgnn_model, loader=test_loader,
                                                      device=DEVICE, threshold=network_model_obj.tgnn_threshold)
    results['test_metrics'] = test_metrics
    results['classifier_oos'] = (np.asarray(y_true_test), np.asarray(y_prob_test))
    print(f"\n[Test Evaluation] Out-of-sample test set (n={test_metrics['n_total']}, "
          f"positives={test_metrics['n_positive']}, threshold={test_metrics['threshold']: .4f}): ")
    print(f"  precision={test_metrics['precision']: .4f}  recall={test_metrics['recall']: .4f}  "
          f"f1={test_metrics['f1']: .4f}  auc={test_metrics['auc']: .4f}")
    if make_plots:
        _plot_test_evaluation(network_model_obj, test_metrics, y_prob_test, y_true_test, figures_dir)
    ####################################################################################################################
    ############     Crash TEST: H_bar^N and F_0 on the validation block, checks 1-3 and 5-6 on the test block   #####
    ####################################################################################################################
    network_model_obj.fit_precrash_reference_graphs(n_samples=mc_samples, mc_dropout_p=mc_dropout_p)
    vkw = dict(mc_dropout_p_grid=(None, 0.1, 0.2, 0.3, 0.4), n_samples_grid=(15, 30, 50, 100),
               M_values=(5, 10, 20, 40, 80, 160))
    vkw.update(validation_kwargs or {})
    precrash_report = run_full_precrash_validation(network_model_obj, test_loader,
                                                   normal_loader=network_model_obj.tgnn_val_loader,
                                                   alpha_levels=alpha_levels, horizons_steps=horizons_steps,
                                                   n_samples=mc_samples, mc_dropout_p=mc_dropout_p,
                                                   benchmark_window=benchmark_window,
                                                   benchmark_exclusion=benchmark_exclusion, verbose=verbose, **vkw)
    precrash_report['settings'].update(network_model_obj.graph_settings)
    precrash_report['settings']['onset_calm'] = onset_calm is not None
    results['precrash_report'] = precrash_report
    results['graph_diagnostics'] = precrash_report.get('forecast_content', {}).get('graph')
    if results['graph_diagnostics'] is None and use_tgnn:
        # the statistic uses the observed graph, so the forecast check was not run: still report whether the TGNN's
        # graph forecast beats repeating the last observed graph (the TGNN's own task)
        try:
            results['graph_diagnostics'] = network_model_obj.graph_forecast_diagnostics(test_loader, verbose=False)
        except Exception as exc:
            print(f"[graph forecast] WARNING: skill against persistence not computed ({type(exc).__name__}: {exc})")
    results['precrash_out'] = precrash_out = precrash_report['statistic']
    print_precrash_summary(precrash_report)
    if make_plots:
        plot_precrash(precrash_report, outdir=figures_dir)
        if 'robustness' in precrash_report:
            plot_full_validation_report(precrash_report, outdir=figures_dir)
        plot_null_diagnostics(precrash_report, outdir=figures_dir)
    ####################################################################################################################
    ############              CHECK 4: INCREMENTAL PREDICTIVE VALUE OF T OVER THE SPECTRAL RADIUS (rho)        #########
    ####################################################################################################################
    # Models are FITTED on the training + validation blocks and SCORED on the whole test block, with T
    # centred the same way in every block. The test block uses the SAME T values as the checks above
    # (MC dropout is stochastic, so recomputing would give a slightly different statistic).
    train_loader, val_loader = network_model_obj.tgnn_train_loader, network_model_obj.tgnn_val_loader
    def controls_for(loader):
        Z = compute_network_controls_per_window(loader)
        # competitors: simple statistics of the same transfer-entropy graph (density, total, average, concentration,
        # evenness), and the density / entropy of directed lagged-correlation and Granger graphs on the same windows
        Z.update(network_model_obj.te_network_statistics(loader))
        Z.update(network_model_obj.lagged_network_statistics(loader, network_table))
        if crash_state is not None:
            stamps = pd.DatetimeIndex(network_model_obj.sample_timestamps(loader, which='last_input'))
            state = crash_state.copy()
            if stamps.tz is not None and state.index.tz is None:
                state.index = state.index.tz_localize(stamps.tz)
            elif stamps.tz is not None:
                state.index = state.index.tz_convert(stamps.tz)
            elif state.index.tz is not None:
                state.index = state.index.tz_convert('UTC').tz_localize(None)
            for column in state.columns:
                Z[str(column)] = state[column].reindex(stamps).to_numpy(dtype=float)
        return Z

    train_out = network_model_obj.compute_precrash_statistic(train_loader, n_samples=mc_samples,
                                                             mc_dropout_p=mc_dropout_p)
    H_train, labels_train = train_out['H_candidate_mc_mean'], train_out['labels']
    H_val, labels_val = precrash_report['reference']['H'], precrash_report['reference']['labels']
    fixed_centre = precrash_report['H_normal']
    T_train = statistic_for_block(H_train, labels_train, np.array([]), np.array([]), benchmark_window, fixed_centre,
                                  exclusion=benchmark_exclusion)
    T_val = statistic_for_block(H_val, labels_val, H_train, labels_train, benchmark_window, fixed_centre,
                                exclusion=benchmark_exclusion)
    fit_targets = [network_model_obj.horizon_targets(loader, horizons_steps) for loader in (train_loader, val_loader)]
    fit_controls = [controls_for(loader) for loader in (train_loader, val_loader)]
    # competitor: the crash probability predicted by the TGNN's classification head (as log-odds). The network was
    # trained on the training block, so its probabilities there are in-sample; the test block is out-of-sample.
    logit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    for controls, loader in zip(fit_controls, (train_loader, val_loader) if use_tgnn else ()):
        controls['tgnn_probability'] = logit(np.asarray(evaluate(
            model=network_model_obj.tgnn_model, loader=loader, device=DEVICE,
            threshold=network_model_obj.tgnn_threshold)[1], dtype=float))
    fit_block = {
        'T': np.r_[T_train, T_val],
        'rho': np.r_[compute_spectral_radius_per_window(network_model_obj, train_loader, network_table),
                     compute_spectral_radius_per_window(network_model_obj, val_loader, network_table)],
        'Z': {name: np.r_[fit_controls[0][name], fit_controls[1][name]] for name in fit_controls[0]},
        'horizon_targets': {k: {key: np.r_[fit_targets[0][k][key], fit_targets[1][k][key]] for key in ('y', 'eligible')}
                            for k in fit_targets[0]}}
    rho_t = compute_spectral_radius_per_window(network_model_obj, test_loader, network_table)
    score_controls = controls_for(test_loader)
    if use_tgnn:
        score_controls['tgnn_probability'] = logit(np.asarray(y_prob_test, dtype=float))
    score_block = {'T': precrash_out['T_mc_mean'], 'rho': rho_t, 'Z': score_controls,
                   'horizon_targets': precrash_report['horizon_targets']}
    incremental_report = run_incremental_value_analysis(
        fit=fit_block, score=score_block, block_len=precrash_report['settings']['block_len'],
        n_bootstrap=n_bootstrap, verbose=verbose)
    results['rho'] = rho_t
    # the competitor statistics of the test windows, saved with the windows (walk_forward_windows.parquet)
    results['test_controls'] = {name: np.asarray(v, dtype=float) for name, v in score_controls.items()}
    results['incremental_report'] = incremental_report
    print_incremental_summary(incremental_report)
    if make_plots:
        plot_incremental_value(incremental_report, outdir=figures_dir)
    results['report_path'] = write_precrash_report(results, os.path.join(figures_dir, 'precrash_report.md'))
    return results


def pool_walk_forward(folds: list, n_bootstrap: int = 1000, seed: int = 0, steps_per_day: float = 24.0) -> dict:
    """
    Pools the out-of-sample (test) windows of the walk-forward folds, in time order, and recomputes
    size, power and the incremental-value test on the pooled sample. Every window was scored by a
    model, a benchmark and logistic models fitted only on data that precede its own fold's test block.
    """
    reports = [f['precrash_report'] for f in folds]
    alphas = reports[0]['settings']['alpha_levels']
    cat = lambda get: np.concatenate([np.asarray(get(r)) for r in reports])
    bench = {'T': cat(lambda r: r['benchmark']['T']), 'centre': cat(lambda r: r['benchmark']['centre']),
             'p_value': cat(lambda r: r['benchmark']['p_value']), 'pool_size': cat(lambda r: r['benchmark']['pool_size']),
             'crit': {a: cat(lambda r: r['benchmark']['crit'][a]) for a in alphas}}
    for key in ('pool_span', 'pool_post_crash'):
        if all(key in r['benchmark'] for r in reports):
            bench[key] = cat(lambda r: r['benchmark'][key])
    labels = cat(lambda r: r['statistic']['labels'])
    targets = {k: {key: cat(lambda r: r['horizon_targets'][k][key]) for key in ('y', 'eligible')}
               for k in reports[0]['horizon_targets']}
    block_len = reports[0]['settings']['block_len']
    pooled = {'benchmark': bench, 'labels': labels, 'horizon_targets': targets,
              'size': assess_size(bench, labels, block_len, reports[0]['settings']['n_block_boot'], seed),
              'power': assess_power(bench, targets, seed=seed), 'incremental': {}}
    # classification head: pooled out-of-sample AUC
    y, p = (np.concatenate([f['classifier_oos'][i] for f in folds]) for i in (0, 1))
    pooled['classifier_auc'] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float('nan')
    # incremental value: pool each fold's out-of-sample probabilities (models refitted in every fold)
    for k in targets:
        parts = [f['incremental_report'][k]['oos'] for f in folds
                 if 'oos' in f.get('incremental_report', {}).get(k, {})
                 and all(v is not None for v in f['incremental_report'][k]['oos']['prob'].values())]
        if not parts:
            pooled['incremental'][k] = {'warning': 'no fold had crash onsets in both its fitting and its test block'}
            continue
        y_k = np.concatenate([q['y'] for q in parts])
        prob = {name: np.concatenate([q['prob'][name] for q in parts]) for name in parts[0]['prob']}
        paired = lambda base, chal: _bootstrap_auc_brier_diff(y_k, prob[base], prob[chal], n_bootstrap=n_bootstrap,
                                                              seed=seed, block_len=block_len) \
            if base in prob and chal in prob else None
        pooled['incremental'][k] = {
            'n_folds_used': len(parts), 'n_test': int(len(y_k)), 'n_pos_test': int(y_k.sum()),
            'auc': {name: float(roc_auc_score(y_k, v)) for name, v in prob.items()},
            'incremental_H_given_rho': paired('rho', 'combined'),
            'incremental_H_given_rho_and_state': paired('rho_plus_state', 'combined_plus_state'),
            'incremental_H_given_state': paired('state', 'H_plus_state'),
            'incremental_rho_given_state': paired('state', 'rho_plus_state'),
            'incremental_H_given_rho_and_controls': paired('rho_plus_controls', 'combined_plus_controls'),
            'increments': {f'{added} | {given}': paired(base, chal) for added, given, base, chal in INCREMENTS}}
    # calibration of the test on the pooled normal windows, and how its false alarms arrive (runs never cross a fold)
    pooled['calibration'] = calibration_curve(bench['p_value'], labels, block_len=block_len,
                                              n_boot=reports[0]['settings']['n_block_boot'], seed=seed)
    blocks = np.concatenate([np.full(len(r['benchmark']['T']), i) for i, r in enumerate(reports)])
    tested = np.isfinite(bench['T'])
    pooled['false_alarms'] = {a: false_alarm_runs(tested & np.isfinite(bench['crit'][a]) & (bench['T'] > bench['crit'][a]),
                                                  np.where(tested, labels, np.nan), steps_per_day=steps_per_day,
                                                  blocks=blocks)
                              for a in alphas}
    pooled['size_by_fold'] = [r['size'] for r in reports]
    # multiplicity: the PRIMARY family (T added to the drawdown and to rho, every horizon) is Holm-adjusted
    # (family-wise error rate); every gain reported is also Benjamini-Hochberg-adjusted (false-discovery rate)
    keys = [(k, name) for k, r in pooled['incremental'].items() if 'warning' not in r
            for name, d in r['increments'].items() if d]
    raw = lambda k, name: pooled['incremental'][k]['increments'][name]['p_value_auc']
    for (k, name), p_adj in zip(keys, adjust_pvalues([raw(k, n) for k, n in keys], 'bh')):
        pooled['incremental'][k]['increments'][name]['p_bh'] = p_adj
    primary = [(k, name) for k, name in keys if name in PRIMARY_GAINS]
    for (k, name), p_adj in zip(primary, adjust_pvalues([raw(k, n) for k, n in primary], 'holm')):
        pooled['incremental'][k]['increments'][name]['p_holm'] = p_adj
    return pooled


# The primary tests of the chapter: what T adds to the variable the crash state is defined from, and to the
# conventional network statistic. Their p-values are Holm-adjusted together across horizons.
PRIMARY_GAINS = ('T | drawdown', 'T | rho')


def write_walk_forward_report(folds: list, pooled: dict, settings: dict, path: str, episodes: list = None,
                              windows: pd.DataFrame = None, provenance: dict = None) -> str:
    """
    Writes the pooled walk-forward results and the per-fold table to a Markdown file. `windows` (one row per
    out-of-sample window, fold_windows_frame) adds the size by quarter and the reference-set diagnostics;
    `provenance` (code_provenance) is written at the end.
    """
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    num = lambda x, fmt='.3f': 'n/a' if x is None or not np.isfinite(x) else format(x, fmt)
    labels = pooled['labels']
    steps_per_day = float(settings.get('steps_per_day') or 24)
    onset_text = ("- Power and the incremental-value test use crash ONSETS: windows whose last observed step was "
                  "normal" + (f" and calm (scaled drawdown above -{settings['onset_max_drawdown']:g} kappa, i.e. the "
                              "market not already close to the crash threshold)" if settings.get('onset_max_drawdown')
                              else "") + ".")
    bw = settings.get('benchmark_window')
    reference_text = ("- Reference set of the test: " + (
        "the normal windows of the validation block (fixed)." if not bw else
        f"the normal windows among the {int(bw)} windows before t ({bw / steps_per_day:.0f} days). A window enters "
        "once its label (the crash state one step after its last input) is observed, and leaves when it is older "
        f"than {int(bw)} windows; at least {MIN_POOL} normal windows are always used.")
        + (f" Normal windows within {int(settings['benchmark_exclusion'])} windows after a crash window are left out."
           if settings.get('benchmark_exclusion') else ""))
    out = ["# Crash test -- walk-forward (expanding-window) report", "",
           "## Design", "",
           f"- {settings['n_folds']} folds. The last {settings['oos_frac']:.0%} of the samples is cut into "
           f"{settings['n_folds']} consecutive test blocks.",
           "- In each fold the neural network (TGNN) is retrained from scratch on every sample before the validation block "
           f"(expanding window), selected on the validation block ({settings['val_frac']:.0%} of the sample, just "
           "before the test block), and evaluated on the test block only.",
           "- The benchmark (`H_bar^N`, `F_0`) and the logistic models of the incremental-value test are re-estimated "
           "in every fold from data that precede the fold's test block.",
           f"- A purge gap of {settings['embargo']} samples is dropped before every validation and test block.",
           "- Pooled results concatenate the test blocks of all folds in time order; no window is used twice.",
           (f"- Graphs: effective transfer entropy above a noise floor of {settings['te_surrogates']} shuffles"
            + edge_filter_text(settings) + "." if settings.get('te_surrogates') else
            "- Graphs: raw transfer entropy (no noise floor)."), onset_text, reference_text, "",
           "## Folds", "",
           "| fold | train | val | test | test period | pre-crash windows | onsets t+1 | 𝒯 undefined | AUC of 𝒯 t+1 | "
           "AUC of ρ t+1 | AUC of the TGNN t+1 | TGNN graph skill vs persistence | baseline AUC |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in folds:
        k1 = next(iter(f['precrash_report']['horizon_targets']))
        tg = f['precrash_report']['horizon_targets'][k1]
        inc = f.get('incremental_report', {}).get(k1, {})
        H_fold = np.asarray(f['precrash_report']['statistic'].get('H_candidate_mc_mean', []), dtype=float)
        skill = (f.get('graph_diagnostics') or {}).get('skill_vs_persistence')
        out.append(f"| {f['fold'] + 1} | {f['n_train']} | {f['n_val']} | {f['n_test']} | {f['test_start']} to "
                   f"{f['test_end']} | {int(np.sum(f['precrash_report']['statistic']['labels'] == 1))} | "
                   f"{int(np.sum(tg['eligible'] & (tg['y'] == 1)))} | "
                   f"{(f'{np.mean(~np.isfinite(H_fold)):.1%}' if len(H_fold) else 'n/a')} | "
                   f"{num(f['precrash_report']['power']['auc'][k1])} | {num(inc.get('auc', {}).get('rho'))} | "
                   f"{num(f['test_metrics']['auc'])} | {num(skill, '+.3f')} | {num(f['baseline'].get('test'))} |")
    out += ["", "𝒯 undefined: share of test windows whose graph has no edge left after the edge test (the entropy is "
            "then undefined and the window is not tested). TGNN graph skill: 1 - TV(model) / TV(persistence) of the "
            "TGNN's one-step graph forecast; negative = worse than repeating the last observed graph."]
    if episodes:
        first_h = next(k for k in episodes[0] if k.startswith('onset_windows_t'))
        dur = lambda x: 'n/a' if x is None else f'{x:.1f}'
        out += ["", "## Crash episodes by test block", "",
                "An episode is a run of consecutive hours in the crash state. The effective sample of the power and "
                "incremental-value results is the number of episodes, not the number of hourly windows.", "",
                f"| test block | period | windows | crash windows | episodes | onset windows (t+{first_h[len('onset_windows_t'):]}) | "
                "mean duration (h) | median duration (h) | longest (h) |", "|---|---|---|---|---|---|---|---|---|"]
        for e in episodes:
            out.append(f"| {'all' if e['fold'] == 'all' else e['fold']} | {e['start'][:10]} to {e['end'][:10]} | "
                       f"{e['n_windows']} | {e['crash_windows']} | {e['n_episodes']} | {e[first_h]} | "
                       f"{dur(e['duration_mean'])} | {dur(e['duration_median'])} | {dur(e['duration_max'])} |")
    out += ["", "## Pooled out-of-sample results", "",
            f"{len(labels)} test windows: {int(np.sum(labels == 0))} normal, {int(np.sum(labels == 1))} pre-crash. "
            f"Pooled AUC of the TGNN's crash probability: {num(pooled['classifier_auc'])}.", "",
            "### 1. Size", "", "| alpha | empirical size | 95% CI | alpha inside CI |", "|---|---|---|---|"]
    for a, r in pooled['size'].items():
        out.append(f"| {a:g} | n/a | n/a | n/a |" if 'warning' in r else
                   f"| {a:g} | {r['size']:.3f} | {ci(r['size_ci'])} | {'yes' if r['alpha_in_ci'] else 'NO'} |")
    cal = pooled.get('calibration') or {}
    if cal.get('grid'):
        out += ["", "### 1b. Calibration of the test", "",
                "The critical values are empirical quantiles of a reference set of earlier normal windows, so no "
                "distributional result guarantees the level; validity is checked here on the held-out normal windows. "
                "A valid test rejects at rate alpha at every level (its p-values are uniform); normality of 𝒯 is not "
                "required. Rejection here means p-value at most the level.", "",
                "| level | rejection rate | 95% CI | level inside CI |", "|---|---|---|---|"]
        out += [f"| {r['alpha']:g} | {r['size']:.3f} | {ci(r['ci'])} | {'yes' if r['alpha_in_ci'] else 'NO'} |"
                for r in cal['grid']]
        out += ["", f"Kolmogorov-Smirnov distance between the {cal['n']} p-values and the uniform distribution: "
                f"{cal['ks']:.3f} (no p-value is given: the windows overlap, so the usual one would assume too much). "
                f"Histogram of the p-values in {cal['n_bins']} equal bins (each should hold about "
                f"{cal['n'] / cal['n_bins']:.0f}): " + ", ".join(str(c) for c in cal['hist']) + "."]
        pools = np.asarray(pooled['benchmark'].get('pool_size', []), dtype=float)
        pools = pools[pools > 0]
        if len(pools) and 1 / (pools.min() + 1) > min(r['alpha'] for r in cal['grid']):
            out += ["", f"A reference set of n windows cannot give a p-value below 1 / (n + 1); the smallest set here has "
                    f"{int(pools.min())} windows, so levels below {1 / (pools.min() + 1):.3f} cannot be reached by every "
                    "window and their rejection rate is conservative."]
    if pooled.get('size_by_fold'):
        levels = list(pooled['size'])
        out += ["", "Empirical size by test block (95% block-bootstrap interval):", "",
                "| test block | " + " | ".join(f"level {a:g}" for a in levels) + " |", "|---|" + "---|" * len(levels)]
        for i, sz in enumerate(pooled['size_by_fold'], start=1):
            out.append(f"| {i} | " + " | ".join('n/a' if 'size' not in sz.get(a, {}) else
                                                 f"{sz[a]['size']:.3f} {ci(sz[a]['size_ci'])}" for a in levels) + " |")
    if windows is not None and len(windows):
        a_mid = sorted(pooled['size'])[len(pooled['size']) // 2]
        crit_col = f'crit_{a_mid:g}'
        if crit_col in windows:
            w = windows[(windows['label'] == 0) & np.isfinite(windows['T']) & np.isfinite(windows[crit_col])]
            if len(w):
                stamps = pd.DatetimeIndex(w['timestamp'])
                quarter = (stamps.tz_convert(None) if stamps.tz is not None else stamps).to_period('Q').astype(str)
                rate = (w['T'] > w[crit_col]).groupby(np.asarray(quarter)).agg(['mean', 'size'])
                out += ["", f"Empirical size at level {a_mid:g} by calendar quarter (normal windows):", "",
                        "| quarter | size | normal windows |", "|---|---|---|"]
                out += [f"| {q} | {r['mean']:.3f} | {int(r['size'])} |" for q, r in rate.iterrows()]
    if pooled.get('false_alarms'):
        out += ["", "How false alarms arrive on normal windows (consecutive windows overlap, so rejections come in "
                "runs; a run is a stretch of consecutive rejected normal windows):", "",
                "| level | false-alarm rate | alarms per day | alarm runs | runs per week | mean run (windows) | "
                "longest run |", "|---|---|---|---|---|---|---|"]
        for a, r in pooled['false_alarms'].items():
            out.append(f"| {a:g} | {num(r['rate'])} | {num(r['alarms_per_day'], '.2f')} | {r['runs']} | "
                       f"{num(r['runs_per_week'], '.2f')} | {num(r['mean_run'], '.1f')} | {r['max_run']} |")
    if windows is not None and 'pool_size' in windows:
        out += ["", "### 1c. Reference set of the test", "",
                "Each tested window has its own reference set of earlier normal windows (see Design). Its size, the "
                "age of its oldest member and the share of its members that come within one day after a crash:", "",
                "| test block | mean size | smallest | mean age of oldest member (days) | mean share after a crash |",
                "|---|---|---|---|---|"]
        for fold_id, w in list(windows.groupby('fold')) + [('all', windows)]:
            w = w[np.isfinite(w['pool_size']) & (w['pool_size'] > 0)]
            if not len(w):
                continue
            span = w['pool_span'].mean() / steps_per_day if 'pool_span' in w else None
            post = w['pool_post_crash'].mean() if 'pool_post_crash' in w else None
            out.append(f"| {fold_id} | {w['pool_size'].mean():.0f} | {int(w['pool_size'].min())} | "
                       f"{num(span, '.1f')} | {num(post, '.1%')} |")
    out += ["", "### 2. Power by horizon (crash onsets only)", "",
            "| alpha | horizon | power | 95% CI | false-positive rate | pre-crash windows | crash episodes |",
            "|---|---|---|---|---|---|---|"]
    for a, by_k in pooled['power']['by_alpha'].items():
        for k, r in by_k.items():
            out.append(f"| {a:g} | t+{k} | n/a | n/a | n/a | {r['warning']} | |" if 'warning' in r else
                       f"| {a:g} | t+{k} | {r['power']:.3f} | {ci(r['power_ci'])} | {r['false_positive_rate']:.3f} | "
                       f"{r['n_pre_crash']} | {r['n_episodes']} |")
    out += ["", "AUC of 𝒯 (threshold-free): " + ", ".join(f"t+{k}: {num(v)}" for k, v in pooled['power']['auc'].items())]
    null_T = np.asarray(pooled['benchmark']['T'], dtype=float)
    null_T = null_T[(np.asarray(pooled['labels']) == 0) & np.isfinite(null_T)]
    if len(null_T) > 3:
        z = (null_T - null_T.mean()) / null_T.std()
        qs = np.quantile(null_T, [0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
        out += ["", "### Empirical distribution of 𝒯 under the null (normal out-of-sample windows, all folds)", "",
                "| n | mean | sd | skewness | excess kurtosis | 1% | 5% | 25% | median | 75% | 90% | 95% | 99% |",
                "|---|" + "---|" * 12,
                f"| {len(null_T)} | {null_T.mean():+.4f} | {null_T.std(ddof=1):.4f} | {np.mean(z ** 3):+.2f} | "
                f"{np.mean(z ** 4) - 3:+.2f} | " + " | ".join(f"{q:+.4f}" for q in qs) + " |", "",
                "Each value is centred on its own rolling benchmark. The 90%, 95% and 99% quantiles are the pooled "
                "counterparts of the critical values; the test itself uses the quantile of each date's own reference "
                "set. See walk_forward_null_diagnostics.pdf."]
    ok_inc = [r for r in pooled['incremental'].values() if 'warning' not in r]
    present = lambda ms: [(m, display(MODEL_LABELS[m], html=False)) for m in ms
                          if m in MODEL_LABELS and any(r['auc'].get(m) is not None for r in ok_inc)]
    gain = lambda r, m: (lambda d: 'n/a' if not d else f"{d['mean_delta_auc']:+.3f} ({d['p_value_auc']:.3f})")(
        r['increments'].get(f'T | {MODEL_LABELS[m]}'))

    def rival_table(rivals):
        rows = ["| horizon | 𝒯 | " + " | ".join(label for _, label in rivals) + " | "
                + " | ".join(f"𝒯 added to {label}" for _, label in rivals) + " |", "|---|---|" + "---|" * (2 * len(rivals))]
        for k, r in pooled['incremental'].items():
            if 'warning' not in r:
                rows.append(f"| t+{k} | {num(r['auc'].get('H'))} | " + " | ".join(num(r['auc'].get(m)) for m, _ in rivals)
                            + " | " + " | ".join(gain(r, m) for m, _ in rivals) + " |")
        return rows

    primary = present(('state', 'rho', 'vol', 'fc'))
    if primary:
        out += ["", "### Headline: does 𝒯 add to what is already known?", "",
                "Out-of-sample AUC of each variable alone, and the gain in AUC from adding 𝒯 to it (one-sided paired "
                "block-bootstrap p-value in brackets). The PRIMARY test is 𝒯 added to the current drawdown: the crash "
                "state is a threshold crossing of the scaled drawdown, so the drawdown itself is the natural predictor, "
                "and 𝒯 is only useful if it adds to it. 𝒯 added to ρ (the correlation spectral radius) is the "
                "network comparison. \"Volatility\" is the standard deviation of the index returns over the previous "
                "day; \"TGNN\" is the crash probability at t+1 predicted by the neural network.", ""] + rival_table(primary)
    networks = present(tuple(design for design, label in MODEL_LABELS.items()
                             if label in TE_SUMMARIES + OTHER_NETWORKS))
    if networks:
        out += ["", "### Network competitors of 𝒯", "",
                "The same comparison against simpler statistics of the same transfer-entropy graph (\"TE density\", "
                "\"total TE\", \"average TE\", \"TE concentration\" = Herfindahl index of the out-strengths), against "
                "\"TE evenness\" (the entropy normalised by each node's own number of edges: 𝒯 without its density "
                "part), and against the density and entropy of directed lagged-correlation and pairwise Granger graphs "
                "estimated on the same windows with the same multiple-testing control. If 𝒯 adds nothing to one of "
                "them, that simpler statistic carries its information.", ""] + rival_table(networks)
    out += ["", "### 3. Incremental value over the correlation spectral radius", "",
            "Out-of-sample AUC of the seven models built from the statistic 𝒯, the spectral radius ρ and the "
            "market's current drawdown (each alone, every pair, all three):", "",
            "PLACEHOLDER_POOLED_HEADER"]
    ok_p = [r for r in pooled['incremental'].values() if 'warning' not in r]
    models = [m for m in MODEL_LABELS if any(r['auc'].get(m) is not None for r in ok_p)]
    gains = [i for i in INCREMENTS if any(r['increments'].get(f'{i[0]} | {i[1]}') for r in ok_p)]
    out[-1:] = ["| horizon | " + " | ".join(display(MODEL_LABELS[m], html=False) for m in models) + " | scored on (onsets) | folds used |",
                "|---|" + "---|" * (len(models) + 2)]
    for k, r in pooled['incremental'].items():
        if 'warning' in r:
            out.append(f"| t+{k} | {r['warning']} |" + " |" * (len(models) + 1))
            continue
        out.append(f"| t+{k} | " + " | ".join(num(r['auc'].get(m)) for m in models)
                   + f" | {r['n_test']} ({r['n_pos_test']}) | {r['n_folds_used']} |")
    out += ["", "### 4. Gain in AUC from adding one variable to a model that does not contain it", "",
            "p-value in brackets (unadjusted; see 4b for the adjusted ones). The primary tests are 𝒯 added to the "
            "drawdown and 𝒯 added to ρ.", "",
            "| horizon | " + " | ".join(display_increment(added, given, html=False) for added, given, _, _ in gains)
            + " | 𝒯 added to ρ + all controls |", "|---|" + "---|" * (len(gains) + 1)]
    cell = lambda d: f"{num(d['mean_delta_auc'], '+.3f')} ({num(d['p_value_auc'])})" if d else 'n/a'
    for k, r in pooled['incremental'].items():
        if 'warning' in r:
            continue
        out.append(f"| t+{k} | " + " | ".join(cell(r['increments'].get(f'{added} | {given}'))
                                               for added, given, _, _ in gains)
                   + f" | {cell(r['incremental_H_given_rho_and_controls'])} |")
    ok_items = [(k, r) for k, r in pooled['incremental'].items() if 'warning' not in r]
    prim = [g for g in PRIMARY_GAINS if any(r['increments'].get(g) for _, r in ok_items)]
    if prim:
        adj_cell = lambda d, key: 'n/a' if not d or d.get(key) is None else \
            f"{num(d['mean_delta_auc'], '+.3f')} ({num(d[key])})"
        out += ["", "### 4b. Multiple testing", "",
                f"Primary tests, Holm-adjusted together across the {len(prim)} comparisons and every horizon (family-wise "
                "error rate); adjusted p-value in brackets:", "",
                "| horizon | " + " | ".join(display_increment(*g.split(' | '), html=False) for g in prim) + " |",
                "|---|" + "---|" * len(prim)]
        out += [f"| t+{k} | " + " | ".join(adj_cell(r['increments'].get(g), 'p_holm') for g in prim) + " |"
                for k, r in ok_items]
        out += ["", "Every gain of section 4, Benjamini-Hochberg-adjusted over all of them (false-discovery rate):", "",
                "| horizon | " + " | ".join(display_increment(added, given, html=False) for added, given, _, _ in gains)
                + " |", "|---|" + "---|" * len(gains)]
        out += [f"| t+{k} | " + " | ".join(adj_cell(r['increments'].get(f'{added} | {given}'), 'p_bh')
                                           for added, given, _, _ in gains) + " |" for k, r in ok_items]
    tg_lines = []
    skills = [(f.get('graph_diagnostics') or {}).get('skill_vs_persistence') for f in folds]
    skills = [x for x in skills if x is not None and np.isfinite(x)]
    if skills:
        tg_lines.append(f"its one-step graph forecast has a skill against persistence between {min(skills):+.3f} and "
                        f"{max(skills):+.3f} across the test blocks (negative = worse than repeating the last graph)")
    if np.isfinite(pooled.get('classifier_auc', np.nan)):
        tg_lines.append(f"its crash probability has a pooled out-of-sample AUC of {pooled['classifier_auc']:.3f}")
    k_first = ok_items[0][0] if ok_items else None
    if k_first is not None:
        r0 = pooled['incremental'][k_first]['increments']
        for g in ('T | TGNN', 'TGNN | T'):
            if r0.get(g):
                tg_lines.append(f"{display_increment(*g.split(' | '), html=False)} at t+{k_first}: "
                                f"{r0[g]['mean_delta_auc']:+.3f} (p = {r0[g]['p_value_auc']:.3f})")
    if tg_lines:
        out += ["", "### 5. Role of the TGNN", "",
                "The TGNN asks whether a flexible nonlinear temporal graph model that forecasts the next graph and the "
                "crash state can subsume the information in 𝒯. Here " + "; ".join(tg_lines) + "."]
    out += ["", "Pooled AUCs rank the out-of-sample probabilities of all folds together; each fold's probabilities "
            "come from logistic models fitted on that fold's training and validation blocks. p-values are one-sided "
            "paired block-bootstrap p-values for H0: the added variable brings no out-of-sample AUC. \"Drawdown\" is "
            "the current scaled drawdown, the variable the crash state is defined from; \"volatility\" is the standard "
            "deviation of the index returns over the preceding day; \"all controls\" adds density and total edge "
            "weight, which are computed from the same graph as T, and the volatility when it is supplied.", "",
            "Statistic: " + ("entropy of the graph observed at t (no model)."
                             if settings.get('statistic_source') == 'observed' else
                             "entropy of the model's one-step-ahead forecast graph."), "",
            "The full report of each fold is in `fold_<k>/precrash_report.md`.", ""]
    if provenance:
        out += ["## Provenance", "",
                f"Written {provenance.get('written')} by `{provenance.get('command')}` (Python {provenance.get('python')}).",
                "Code (md5 of each source file): " + ", ".join(f"`{name}` {digest[:8]}" for name, digest in
                                                              sorted(provenance.get('code', {}).items())) + ".", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write("\n".join(out))
    print(f"[write_walk_forward_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path


# ======================================================================================================================
# Walk-forward: saved summary and pooled figures
# ======================================================================================================================
# One colour per variable, the same in every figure (validated for colour-blind separation); text stays in ink.
# WF_COLOURS = {'T': '#2a78d6', 'rho': '#eb6834', 'drawdown': '#1baf7a', 'volatility': '#4a3aa7', 'TGNN': '#c2388b'}
WF_COLOURS = {'T': '#2a78d6', 'rho': '#eb6834', 'TGNN': '#c2388b', 'T + rho': '#1baf7a',
              'T + TGNN': '#4a3aa7', 'drawdown': '#0b0b0b', 'T + drawdown': '#6b6b6b', 'volatility': '#9467bd',
              # simple statistics of the transfer-entropy graph (closer network competitors of T)
              'TE density': '#b8860b', 'total TE': '#5f8f2e', 'average TE': '#8c564b', 'TE concentration': '#17a2b8',
              # T without its density part, and directed lagged-dependence graphs on the same windows
              'TE evenness': '#d62728', 'lagged-correlation density': '#e377c2', 'lagged-correlation entropy': '#7f7f7f',
              'Granger density': '#bcbd22', 'Granger entropy': '#1f77b4'}
WF_INK, WF_MUTED, WF_GRID = '#0b0b0b', '#52514e', '#e6e5e0'


def walk_forward_summary(folds: list, pooled: dict, settings: dict) -> dict:
    """Plain-number summary of a walk-forward run (JSON-serialisable): everything the pooled figures need."""
    num = lambda x: None if x is None or not np.isfinite(x) else float(x)
    horizons = [int(k) for k in pooled['horizon_targets']]
    out = {'settings': {**{k: (v if isinstance(v, (str, type(None))) else float(v)) for k, v in settings.items()},
                        'horizons': horizons}, 'folds': [], 'size': {}, 'power': {}, 'incremental': {},
           'auc_T': {str(k): num(v) for k, v in pooled['power']['auc'].items()},
           'n_windows': int(len(pooled['labels'])), 'classifier_auc': num(pooled['classifier_auc'])}
    # the statistic on the NORMAL out-of-sample windows of every fold: the pooled sample from F_0
    T_all = np.asarray(pooled['benchmark']['T'], dtype=float)
    out['null_T'] = [round(float(v), 6) for v in T_all[(np.asarray(pooled['labels']) == 0) & np.isfinite(T_all)]]
    for f in folds:
        inc = f.get('incremental_report', {})
        out['folds'].append({
            'fold': int(f['fold']) + 1, 'n_train': int(f['n_train']), 'n_test': int(f['n_test']),
            'test_start': f['test_start'], 'test_end': f['test_end'],
            'auc_T': {str(k): num(v) for k, v in f['precrash_report']['power']['auc'].items()},
            'auc_rho': {str(k): num(inc.get(k, {}).get('auc', {}).get('rho')) for k in horizons},
            'auc_TGNN': {str(k): num(inc.get(k, {}).get('auc', {}).get('fc')) for k in horizons},
            'tgnn_skill': num((f.get('graph_diagnostics') or {}).get('skill_vs_persistence')),
            #'auc_volatility': {str(k): num(inc.get(k, {}).get('auc', {}).get('vol')) for k in horizons},
            'onsets': {str(k): int(np.sum(t['eligible'] & (t['y'] == 1)))
                       for k, t in f['precrash_report']['horizon_targets'].items()}})
    for a, r in pooled['size'].items():
        out['size'][f'{a:g}'] = None if 'warning' in r else {
            'size': num(r['size']), 'ci': [num(c) for c in r['size_ci']], 'alpha_in_ci': bool(r['alpha_in_ci'])}
    for a, by_k in pooled['power']['by_alpha'].items():
        out['power'][f'{a:g}'] = {str(k): None if 'warning' in r else {
            'power': num(r['power']), 'ci': [num(c) for c in r['power_ci']],
            'false_positive_rate': num(r['false_positive_rate']), 'n_pre_crash': int(r['n_pre_crash']),
            'n_episodes': int(r['n_episodes'])} for k, r in by_k.items()}
    for k, r in pooled['incremental'].items():
        out['incremental'][str(k)] = None if 'warning' in r else {
            'n_test': r['n_test'], 'n_pos_test': r['n_pos_test'],
            'auc': {MODEL_LABELS[m]: num(r['auc'].get(m)) for m in MODEL_LABELS},
            'increments': {name: None if d is None else {'delta_auc': num(d['mean_delta_auc']), 'p': num(d['p_value_auc']),
                                                         'p_bh': d.get('p_bh'), 'p_holm': d.get('p_holm')}
                           for name, d in r['increments'].items()}}
    out['calibration'] = pooled.get('calibration')
    out['false_alarms'] = {f'{a:g}': r for a, r in (pooled.get('false_alarms') or {}).items()}
    return out


def plot_walk_forward(summary: dict, outdir: str) -> list:
    """
    Figures of the POOLED walk-forward results, one PDF each, written to `outdir`:
      walk_forward_size.pdf        empirical size against the nominal level
      walk_forward_power.pdf       power and false-alarm rate by horizon, one panel per level
      walk_forward_models.pdf      out-of-sample AUC of the seven models (T, rho, drawdown, pairs, all), by horizon
      walk_forward_gains.pdf       gain in AUC from adding each variable to the models that lack it
      walk_forward_by_fold.pdf     AUC of T and of rho in each test block
      walk_forward_null_diagnostics.pdf   empirical CDF of T on the normal out-of-sample windows of all folds, the
                                   histogram of their p-values and the calibration curve (plot_null_diagnostics)
      walk_forward_reference_set.pdf      size and mean entropy of the reference set of the test over time
    `summary` is the dictionary of walk_forward_summary (also saved as walk_forward_results.json, so the
    figures can be redrawn with `python main.py --replot <that file>` without rerunning anything).
    """
    from plotly.subplots import make_subplots
    os.makedirs(outdir, exist_ok=True)
    horizons = [str(k) for k in summary['settings']['horizons']]
    hx = [f't+{k}' for k in horizons]
    base = dict(paper_bgcolor='white', plot_bgcolor='white', font=dict(color=WF_INK, size=13),
                margin=dict(l=70, r=30, t=95, b=60))
    written = []

    def finish(fig, name, legend=True):
        fig.update_xaxes(showline=True, linecolor=WF_MUTED, showgrid=False, ticks='outside', tickcolor=WF_MUTED)
        fig.update_yaxes(showline=False, showgrid=True, gridcolor=WF_GRID, zeroline=False)
        fig.update_layout(showlegend=legend, legend=dict(orientation='h', yanchor='bottom', y=-0.32, x=0), **base)
        path = os.path.join(outdir, name)
        fig.write_image(path)
        written.append(path)

    def err(values, cis):
        return dict(type='data', array=[c[1] - v for v, c in zip(values, cis)],
                    arrayminus=[v - c[0] for v, c in zip(values, cis)], thickness=1.5, width=6, color=WF_MUTED)

    # ---- 1. size -----------------------------------------------------------------------------------------------
    rows = [(a, r) for a, r in summary['size'].items() if r]
    if rows:
        alphas, sizes = [a for a, _ in rows], [r['size'] for _, r in rows]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=alphas, y=[float(a) for a in alphas], mode='markers', name='Nominal level',
                                 marker=dict(symbol='line-ew-open', size=44, color=WF_INK,
                                             line=dict(width=2, color=WF_INK))))
        fig.add_trace(go.Scatter(x=alphas, y=sizes, mode='markers+text', name='Empirical size (95% interval)',
                                 marker=dict(size=11, color=WF_COLOURS['T']), error_y=err(sizes, [r['ci'] for _, r in rows]),
                                 text=[f'{s:.3f}' for s in sizes], textposition='middle right',
                                 textfont=dict(color=WF_INK)))
        fig.update_layout(title='Empirical Size of &#x1D4AF; Across Nominal Significance Levels'
                                '<br><sup>Pooled out-of-sample normal-regime observations '
                                '(95% moving-block bootstrap intervals)</sup>',
                          xaxis=dict(title='Nominal level', type='category'),
                          yaxis=dict(title='Rejection rate', rangemode='tozero'), width=780, height=480)
        finish(fig, 'walk_forward_size.pdf')
    # ---- 2. power by horizon, one panel per level --------------------------------------------------------------
    levels = list(summary['power'])
    fig = make_subplots(rows=1, cols=len(levels), shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f'\u03b1 = {a}' for a in levels])
    for c, a in enumerate(levels, start=1):
        ok = [k for k in horizons if summary['power'][a].get(k)]
        r = [summary['power'][a][k] for k in ok]
        x = [f't+{k}' for k in ok]
        fig.add_trace(go.Scatter(x=x, y=[v['false_positive_rate'] for v in r], mode='lines+markers',
                                 name='False-Alarm Rate (Normal Windows)', showlegend=c == 1, legendgroup='fpr',
                                 line=dict(color=WF_MUTED, width=2, dash='dash'),
                                 marker=dict(size=8, symbol='square', color=WF_MUTED)), row=1, col=c)
        fig.add_trace(go.Scatter(x=x, y=[v['power'] for v in r], mode='lines+markers',
                                 name='Power (crash onsets; 95% interval over episodes)', showlegend=c == 1,
                                 legendgroup='power', line=dict(color=WF_COLOURS['T'], width=2),
                                 marker=dict(size=9, color=WF_COLOURS['T']),
                                 error_y=err([v['power'] for v in r], [v['ci'] for v in r])), row=1, col=c)
        fig.update_xaxes(type='category', title_text='Horizon (hours ahead)', row=1, col=c)
    fig.update_yaxes(title_text='Rejection rate', rangemode='tozero', row=1, col=1)
    fig.update_layout(title='Empirical Power and False-Positive Rate of &#x1D4AF; Across Forecast Horizons'
                            '<br><sup>Pooled out-of-sample observations; 95% episode-bootstrap intervals</sup>',
                      width=max(330 * len(levels) + 80, 860), height=490)
    finish(fig, 'walk_forward_power.pdf')
    inc = {k: summary['incremental'].get(k) for k in horizons if summary['incremental'].get(k)}
    if not inc:
        print("[plot_walk_forward] WARNING: walk_forward_models.pdf and walk_forward_gains.pdf NOT drawn: the "
              "incremental-value test has no pooled result at any horizon (no fold had crash onsets in both its "
              "fitting block and its test block). Use a longer sample, fewer folds or a larger --crash_share.")
    if inc:
        models = [m for m in MODEL_LABELS.values() if any(r['auc'].get(m) is not None for r in inc.values())]
        colour = lambda m: WF_COLOURS.get(m, WF_INK)
        fig = make_subplots(rows=1, cols=len(inc), shared_yaxes=True, horizontal_spacing=0.03,
                            subplot_titles=[f't+{k}' for k in inc])
        # the figure shows each predictor alone, and T with the drawdown, rho and the TGNN; the other combinations
        # (with the volatility, the drawdown and the network competitors) are in the tables and the gains figure
        shown_models = [m for m in models if 'volatility' not in m and ('drawdown' not in m or
                                                                         m in ('drawdown', 'T + drawdown'))
                        and (not m.startswith('T + ') or m in ('T + drawdown', 'T + rho', 'T + TGNN'))]
        for c, (k, r) in enumerate(inc.items(), start=1):
            vals = [r['auc'][m] for m in shown_models]
            fig.add_trace(go.Scatter(x=vals, y=[display(m) for m in shown_models], mode='markers+text',
                                     showlegend=False, marker=dict(size=11, color=[colour(m) for m in shown_models]),
                                     text=['' if v is None else f'{v: .2f}' for v in vals], textposition='middle right',
                                     textfont=dict(color=WF_INK, size=11)), row=1, col=c)
            fig.add_vline(x=0.5, line=dict(color=WF_MUTED, width=1, dash='dash'), row=1, col=c)
            low = min([0.38] + [v - 0.04 for v in vals if v is not None])
            fig.update_xaxes(range=[low, 1.08], tickvals=[0.25, 0.5, 0.75, 1.0] if low < 0.25 else [0.5, 0.75, 1.0],
                             title_text='AUC', row=1, col=c)
        fig.update_yaxes(autorange='reversed', showgrid=False)
        fig.update_layout(title='Out-of-Sample Discriminatory Power of Competing Crash Predictors Across '
                                'Forecast Horizons<br><sup>Dashed line: no discriminatory power (AUC = 0.5)</sup>',
                          width=max(250 * len(inc) + 170, 980), height=max(450, 170 + 26 * len(shown_models)))
        finish(fig, 'walk_forward_models.pdf', legend=False)
        # ---- 4. gains: one panel per variable added ------------------------------------------------------------
        have = lambda added, given: any((r['increments'].get(f'{added} | {given}') or {}).get('delta_auc') is not None
                                        for r in inc.values())
        shown = [i for i in INCREMENTS if have(i[0], i[1]) and (i[:2] == ('T', 'drawdown') or not any(
            word in i[0] or word in i[1] for word in ('volatility', 'drawdown')))]
        # panels: what 𝒯 adds to each competitor (coloured by the competitor), what rho and the TGNN add to 𝒯, and
        # what each simple statistic of the transfer-entropy graph adds to 𝒯
        # panels: what T adds to the drawdown, rho and the TGNN; what rho and the TGNN add to T; and what T adds to
        # each simple statistic of the transfer-entropy graph and to the other directed networks (coloured by it)
        panels = [(f'Contribution of {display("T")}', [i for i in shown if i[0] == 'T' and
                                                       i[1] in ('drawdown', 'rho', 'TGNN')], lambda i: i[1]),
                  (f'Contribution of {display("rho")}', [i for i in shown if i[0] == 'rho'], lambda i: i[0]),
                  ('Contribution of TGNN', [i for i in shown if i[0] == 'TGNN'], lambda i: i[0]),
                  (f'{display("T")} Added to Simple TE Statistics',
                   [i for i in shown if i[0] == 'T' and i[1] in TE_SUMMARIES], lambda i: i[1]),
                  (f'{display("T")} Added to Other Directed Networks',
                   [i for i in shown if i[0] == 'T' and i[1] in OTHER_NETWORKS], lambda i: i[1])]
        panels = [p_ for p_ in panels if p_[1]]
        dashes = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot', '6px,2px,1px,2px']
        fig = make_subplots(rows=1, cols=max(len(panels), 1), shared_yaxes=False, horizontal_spacing=0.06,
                            subplot_titles=[title for title, _, _ in panels])
        for c, (_, lines_, colour_of) in enumerate(panels, start=1):
            for n_, (added, given, base_, chal_) in enumerate(lines_):
                colour = WF_COLOURS.get(colour_of((added, given, base_, chal_)), WF_INK)
                dash = dashes[n_ % len(dashes)]
                res = [inc[k]['increments'].get(f'{added} | {given}') for k in inc]
                y = [None if d is None else d['delta_auc'] for d in res]
                sig = [d is not None and d.get('p') is not None and np.isfinite(d['p']) and d['p'] < 0.05
                       for d in res]
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode='lines', name=display_increment(added, given),   # legend entry: line only
                    line=dict(color=colour, width=2, dash=dash)), row=1, col=c)
                fig.add_trace(go.Scatter(
                    x=[f't+{k}' for k in inc], y=y, mode='lines+markers', showlegend=False,
                    line=dict(color=colour, width=2, dash=dash),
                    marker=dict(size=10, color=[colour if s_ else 'white' for s_ in sig],
                                line=dict(color=colour, width=2))), row=1, col=c)
            fig.add_hline(y=0, line=dict(color=WF_MUTED, width=1), row=1, col=c)
            fig.update_xaxes(type='category', title_text='Horizon (hours ahead)', row=1, col=c)
        fig.update_yaxes(title_text='Gain in AUC', row=1, col=1)
        n_lines = sum(len(l_) for _, l_, _ in panels)
        fig.update_layout(title='Marginal Out-of-Sample Predictive Contribution of Each Predictor Across '
                                'Forecast Horizons<br><sup>Filled marker: p < 0.05 (paired block bootstrap); '
                                'open marker: not significant.</sup>',
                          width=370 * max(len(panels), 1) + 10, height=560 + 22 * max(0, n_lines - 6))
        finish(fig, 'walk_forward_gains.pdf')
        fig.update_layout(legend=dict(orientation='h', yanchor='top', y=-0.2, x=0, entrywidthmode='fraction',
                                      entrywidth=0.195 if len(panels) > 4 else 0.245 if len(panels) > 3 else 0.33))
        fig.write_image(os.path.join(outdir, 'walk_forward_gains.pdf'))
    # ---- 5. by fold ----------------------------------------------------------------------------------------------
    k1 = horizons[0]
    labels = [f"{f['test_start'][:7]}<br>fold {f['fold']}" for f in summary['folds']]
    fig = go.Figure()
    series = {name: [(f.get(key) or {}).get(k1) for f in summary['folds']]
              for name, key in (('T', 'auc_T'), ('rho', 'auc_rho'), ('TGNN', 'auc_TGNN'))}
    # ('volatility', 'auc_volatility')
    series = {name: y for name, y in series.items() if any(v is not None for v in y)}
    for name, y in series.items():
        fig.add_trace(go.Scatter(x=labels, y=y, mode='lines+markers+text' if name == 'T' else 'lines+markers',
                                 name=f'{display(name)} alone',
                                 line=dict(color=WF_COLOURS[name], width=3 if name == 'T' else 2),
                                 marker=dict(size=9, color=WF_COLOURS[name]),
                                 text=['' if v is None else f'{v:.2f}' for v in y], textposition='top center',
                                 textfont=dict(color=WF_INK, size=11)))
    fig.add_hline(y=0.5, line=dict(color=WF_MUTED, width=1, dash='dash'))
    fig.update_layout(title=f'Temporal Stability of Out-of-Sample Discriminatory Power Across Test Blocks over '
                            f'Horizon t+{k1}<br><sup>Dashed line: no discriminatory power (AUC = 0.5)</sup>',
                      xaxis=dict(title='Test block (start month)', type='category'),
                      yaxis=dict(title='AUC', range=[0.2, 1.0]), width=max(140 * len(labels) + 220, 960), height=490)
    finish(fig, 'walk_forward_by_fold.pdf')

    # ---- 6. the statistic under the null -----------------------------------------------------------------------
    if len(summary.get('null_T') or []) >= 3:
        plot_null_diagnostics({'empirical_null': np.asarray(summary['null_T'], dtype=float),
                               'calibration': summary.get('calibration'),
                               'settings': {'alpha_levels': [float(a) for a in summary['size']]}},
                              outdir=outdir, filename='walk_forward_null_diagnostics.pdf')
        written.append(os.path.join(outdir, 'walk_forward_null_diagnostics.pdf'))
    # ---- 7. the reference set of the test over time -----------------------------------------------------------
    ref = summary.get('reference_set')
    if ref and ref.get('timestamp'):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=['Size of the reference set (normal windows)',
                                            'Mean entropy of the reference set (the benchmark H&#772;<sup>N</sup>)'])
        x = pd.to_datetime(ref['timestamp'])
        fig.add_trace(go.Scatter(x=x, y=ref['pool_size'], mode='lines', line=dict(color=WF_COLOURS['T'], width=1.2),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=ref['centre'], mode='lines', line=dict(color=WF_COLOURS['rho'], width=1.2),
                                 showlegend=False), row=2, col=1)
        fig.update_yaxes(title_text='windows', rangemode='tozero', row=1, col=1)
        fig.update_yaxes(title_text='entropy', row=2, col=1)
        fig.update_layout(title='Reference Set of the Test Over the Out-of-Sample Period'
                                '<br><sup>Each tested hour is compared with the normal hours of its own reference set</sup>',
                          width=1000, height=620)
        finish(fig, 'walk_forward_reference_set.pdf', legend=False)
    print(f"[plot_walk_forward] saved {len(written)} figures to {outdir}")
    return written


# ======================================================================================================================
# Walk-forward: one row per out-of-sample window, crash episodes, leave-one-episode-out
# ======================================================================================================================

def _on_stamps(frame, stamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows of a timestamp-indexed frame (or series) at `stamps`, after putting both in the same time zone."""
    out = frame.copy()
    if stamps.tz is not None:
        out.index = out.index.tz_localize(stamps.tz) if out.index.tz is None else out.index.tz_convert(stamps.tz)
    elif out.index.tz is not None:
        out.index = out.index.tz_convert('UTC').tz_localize(None)
    out = out[~out.index.duplicated(keep='last')]
    return out.reindex(stamps)


def fold_windows_frame(res: dict, stamps, fold: int, crash_state: pd.DataFrame = None,
                       market_returns: pd.Series = None) -> pd.DataFrame:
    """
    One row per test window of a walk-forward fold, everything the pooled results are computed from:
    timestamp of the last input, crash label (state one step later), the graph entropy H and the statistic with its
    benchmark (centre, critical value per level, p-value, size / age / post-crash share of the reference set), the
    spectral radius, and per horizon k the target (y_h<k>, eligible_h<k>) and the out-of-sample probability of every
    logistic model (prob_<model>_h<k>, NaN where the window was not scored at that horizon).
    crash_state: its columns (scaled drawdown, realised volatility), observable at the timestamp, are added.
    market_returns: `ret_next`, the index return over the hour that FOLLOWS the timestamp (the hour a decision taken
    at the timestamp is exposed to). It is an outcome, used only by the economic evaluation, never as a predictor.
    """
    rep = res['precrash_report']
    bench = rep['benchmark']
    stamps = pd.DatetimeIndex(stamps)
    df = pd.DataFrame({'fold': int(fold) + 1, 'timestamp': stamps,
                       'label': np.asarray(rep['statistic']['labels'], dtype=float),
                       'H': np.asarray(rep['statistic'].get('H_candidate_mc_mean',
                                                            np.full(len(stamps), np.nan)), dtype=float),
                       'T': np.asarray(bench['T'], dtype=float), 'centre': np.asarray(bench['centre'], dtype=float),
                       'p_value': np.asarray(bench['p_value'], dtype=float)})
    for key in ('pool_size', 'pool_span', 'pool_post_crash'):
        if key in bench:
            df[key] = np.asarray(bench[key], dtype=float)
    if crash_state is not None:
        state = _on_stamps(crash_state, stamps)
        for column in state.columns:
            df[str(column)] = state[column].to_numpy(dtype=float)
    if market_returns is not None:
        df['ret_next'] = _on_stamps(market_returns, stamps).to_numpy(dtype=float)
    for a, c in bench['crit'].items():
        df[f'crit_{a:g}'] = np.asarray(c, dtype=float)
    if res.get('rho') is not None and len(res['rho']) == len(df):
        df['rho'] = np.asarray(res['rho'], dtype=float)
    for name, values in (res.get('test_controls') or {}).items():
        if len(values) == len(df) and name not in df:
            df[name] = values
    for k, tgt in rep['horizon_targets'].items():
        df[f'y_h{k}'] = np.asarray(tgt['y'], dtype=float)
        df[f'eligible_h{k}'] = np.asarray(tgt['eligible'], dtype=bool)
        oos = (res.get('incremental_report') or {}).get(k, {}).get('oos')
        if not oos or 'index' not in oos:
            continue
        for name, prob in oos['prob'].items():
            column = np.full(len(df), np.nan)
            if prob is not None:
                column[np.asarray(oos['index'], dtype=int)] = prob
            df[f'prob_{name}_h{k}'] = column
    return df


def episode_runs(labels: np.ndarray, folds: np.ndarray = None) -> list:
    """(start, end) positions of the runs of consecutive crash labels; a run never crosses a fold boundary."""
    x = np.nan_to_num(np.asarray(labels, dtype=float), nan=0.0) > 0.5
    folds = np.zeros(len(x), dtype=int) if folds is None else np.asarray(folds)
    runs, start = [], None
    for i in range(len(x)):
        if x[i] and start is None:
            start = i
        boundary = i + 1 == len(x) or folds[i + 1] != folds[i] or not x[i + 1]
        if start is not None and boundary:
            runs.append((start, i))
            start = None
    return runs


def episode_table(windows: pd.DataFrame) -> list:
    """Crash episodes of each test block (and of all of them): count, onset windows at t+1, durations (windows)."""
    first_h = min(int(c[len('y_h'):]) for c in windows.columns if c.startswith('y_h'))
    rows = []
    for fold, w in list(windows.groupby('fold')) + [('all', windows)]:
        runs = episode_runs(w['label'].to_numpy(), w['fold'].to_numpy())
        durations = np.array([e - s + 1 for s, e in runs], dtype=float)
        onset = w[f'eligible_h{first_h}'].to_numpy(dtype=bool) & (w[f'y_h{first_h}'].to_numpy() == 1)
        rows.append({'fold': fold if fold == 'all' else int(fold), 'start': str(w['timestamp'].iloc[0]), 'end': str(w['timestamp'].iloc[-1]),
                     'n_windows': int(len(w)), 'n_episodes': int(len(runs)), f'onset_windows_t{first_h}': int(onset.sum()),
                     'crash_windows': int(np.nansum(w['label'].to_numpy() == 1)),
                     'duration_mean': float(durations.mean()) if len(runs) else None,
                     'duration_median': float(np.median(durations)) if len(runs) else None,
                     'duration_max': float(durations.max()) if len(runs) else None})
    return rows


LOEO_GAINS = (('T', 'drawdown', 'state', 'H_plus_state'), ('T', 'rho', 'rho', 'combined'), ('T', 'TGNN', 'fc', 'H_plus_fc'))


def _windows_metrics(w: pd.DataFrame, horizons, alpha: float, n_bootstrap: int, block_len: int, seed: int) -> dict:
    """Power, false-alarm rate and AUC of T, and the gain in AUC of T over each competitor, on a set of windows."""
    out = {}
    T, crit = w['T'].to_numpy(), w[f'crit_{alpha:g}'].to_numpy()
    reject = np.isfinite(T) & np.isfinite(crit) & (T > crit)
    for k in horizons:
        y, elig = w[f'y_h{k}'].to_numpy(), w[f'eligible_h{k}'].to_numpy(dtype=bool) & np.isfinite(T)
        onset, quiet = elig & (y == 1), elig & (y == 0)
        r = {'n_onset_windows': int(onset.sum()),
             'power': float(reject[onset].mean()) if onset.any() else None,
             'false_alarm_rate': float(reject[quiet].mean()) if quiet.any() else None,
             'auc_T': float(roc_auc_score(y[onset | quiet], T[onset | quiet])) if onset.any() and quiet.any() else None}
        for added, given, base, chal in LOEO_GAINS:
            pb, pc = w.get(f'prob_{base}_h{k}'), w.get(f'prob_{chal}_h{k}')
            key = f'{added} | {given}'
            if pb is None or pc is None:
                r[key] = None
                continue
            ok = np.isfinite(pb.to_numpy()) & np.isfinite(pc.to_numpy()) & np.isfinite(y)
            yy = y[ok].astype(int)
            if ok.sum() < 10 or len(np.unique(yy)) < 2:
                r[key] = None
                continue
            d = _bootstrap_auc_brier_diff(yy, pb.to_numpy()[ok], pc.to_numpy()[ok], n_bootstrap=n_bootstrap,
                                          seed=seed, block_len=block_len)
            r[key] = {'delta_auc': float(roc_auc_score(yy, pc.to_numpy()[ok]) - roc_auc_score(yy, pb.to_numpy()[ok])),
                      'p': d['p_value_auc']}
        out[str(k)] = r
    return out


def leave_one_episode_out(windows: pd.DataFrame, alpha: float = 0.1, n_bootstrap: int = 200, block_len: int = 1,
                          seed: int = 0) -> dict:
    """
    Recomputes the pooled out-of-sample results with each crash episode removed in turn. An episode is a run of
    consecutive crash labels in the pooled test windows (not crossing a fold boundary). Removing it drops its crash
    windows and every window that points to its onset at some horizon (the max-horizon windows before it), so the
    episode contributes nothing to power, AUC or the gains in AUC. The models are NOT refitted: each window keeps the
    probability its own fold gave it, so this measures how much the RESULT depends on one event.
    Returns {'full': metrics, 'episodes': [{start, end, duration, n_dropped, metrics}, ...], 'settings': ...}.
    """
    windows = windows.sort_values('timestamp').reset_index(drop=True)
    horizons = sorted(int(c[len('y_h'):]) for c in windows.columns if c.startswith('y_h'))
    h_max = max(horizons)
    full = _windows_metrics(windows, horizons, alpha, n_bootstrap, block_len, seed)
    runs = episode_runs(windows['label'].to_numpy(), windows['fold'].to_numpy())
    episodes = []
    for s_, e_ in runs:
        drop = np.zeros(len(windows), dtype=bool)
        drop[max(0, s_ - h_max + 1):e_ + 1] = True
        kept = windows.loc[~drop]
        episodes.append({'start': str(windows['timestamp'].iloc[s_]), 'end': str(windows['timestamp'].iloc[e_]),
                         'fold': int(windows['fold'].iloc[s_]), 'duration': int(e_ - s_ + 1),
                         'n_dropped': int(drop.sum()),
                         'metrics': _windows_metrics(kept, horizons, alpha, n_bootstrap, block_len, seed)})
    return {'full': full, 'episodes': episodes,
            'settings': {'alpha': alpha, 'n_bootstrap': n_bootstrap, 'block_len': block_len, 'horizons': horizons}}


def write_loeo_report(loeo: dict, path: str) -> str:
    f = lambda x, s='.3f': 'n/a' if x is None else format(x, s)
    st, full, eps = loeo['settings'], loeo['full'], loeo['episodes']
    lines = ["# Crash test -- leave-one-crash-episode-out", "",
             f"{len(eps)} crash episodes in the pooled test blocks. Each row removes ONE episode (its crash windows and "
             f"the {max(st['horizons'])} windows before its onset) and recomputes the pooled results; the models are not "
             f"refitted. Power at the {st['alpha']:g} level; gains in AUC with one-sided paired block-bootstrap "
             f"p-values ({st['n_bootstrap']} replicates, block length {st['block_len']}).", ""]
    for k in [str(h) for h in st['horizons']]:
        gains = [g for g in ('T | drawdown', 'T | rho', 'T | TGNN') if full[k].get(g) is not None]
        lines += [f"## Horizon t+{k}", "",
                  "| removed episode | duration (h) | windows dropped | onset windows left | power | AUC of 𝒯 | "
                  + " | ".join(display_increment(*g.split(' | '), html=False) for g in gains) + " |",
                  "|---|---|---|---|---|---|" + "---|" * len(gains)]
        cell = lambda d: 'n/a' if not d else f"{d['delta_auc']:+.3f} (p={f(d['p'])})"
        lines.append(f"| none (full sample) | | 0 | {full[k]['n_onset_windows']} | {f(full[k]['power'])} | "
                     f"{f(full[k]['auc_T'])} | " + " | ".join(cell(full[k][g]) for g in gains) + " |")
        for e in eps:
            m = e['metrics'][k]
            lines.append(f"| {e['start'][:16]} (fold {e['fold']}) | {e['duration']} | {e['n_dropped']} | "
                         f"{m['n_onset_windows']} | {f(m['power'])} | {f(m['auc_T'])} | "
                         + " | ".join(cell(m.get(g)) for g in gains) + " |")
        for g in gains:
            vals = [e['metrics'][k].get(g) for e in eps if e['metrics'][k].get(g)]
            if not vals:
                continue
            full_sig = full[k][g]['p'] < 0.05
            flips = sum((v['p'] < 0.05) != full_sig for v in vals)
            worst = min(vals, key=lambda v: v['delta_auc'])
            lines += ["", f"- {display_increment(*g.split(' | '), html=False)}: full sample {full[k][g]['delta_auc']:+.3f} "
                      f"(p={full[k][g]['p']:.3f}); without one episode it ranges from {worst['delta_auc']:+.3f} to "
                      f"{max(v['delta_auc'] for v in vals):+.3f}; removing a single episode changes significance at "
                      f"5% in {flips} of {len(vals)} cases."]
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[write_loeo_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path


def plot_loeo(loeo: dict, outdir: str, filename: str = 'walk_forward_loeo.pdf') -> str:
    """Gain in AUC from adding T to the drawdown, rho and the TGNN at the first horizon, each episode removed in turn."""
    from plotly.subplots import make_subplots
    k = str(loeo['settings']['horizons'][0])
    eps = loeo['episodes']
    gains = [g for g in ('T | drawdown', 'T | rho', 'T | TGNN') if loeo['full'][k].get(g)]
    fig = make_subplots(rows=1, cols=max(len(gains), 1), shared_yaxes=False, horizontal_spacing=0.1,
                        subplot_titles=[f"{display_increment(*g.split(' | '))}, t+{k}" for g in gains])
    for c, g in enumerate(gains, start=1):
        colour = WF_COLOURS[g.split(' | ')[1]]
        vals = [e['metrics'][k].get(g) for e in eps]
        x = [e['start'][:10] for e, v in zip(eps, vals) if v]
        y = [v['delta_auc'] for v in vals if v]
        sig = [v['p'] < 0.05 for v in vals if v]
        fig.add_trace(go.Scatter(x=x, y=y, mode='markers', showlegend=False,
                                 marker=dict(size=9, color=[colour if s_ else 'white' for s_ in sig],
                                             line=dict(color=colour, width=2))), row=1, col=c)
        fig.add_hline(y=loeo['full'][k][g]['delta_auc'], line=dict(color=WF_INK, width=1.5, dash='dash'), row=1, col=c)
        fig.add_hline(y=0, line=dict(color=WF_MUTED, width=1), row=1, col=c)
        fig.update_xaxes(title_text='Removed episode (start date)', type='category', tickangle=-60, row=1, col=c)
    fig.update_yaxes(title_text='Gain in AUC', row=1, col=1)
    fig.update_xaxes(showline=True, linecolor=WF_MUTED, showgrid=False, ticks='outside', tickcolor=WF_MUTED)
    fig.update_yaxes(showline=False, showgrid=True, gridcolor=WF_GRID, zeroline=False)
    fig.update_layout(title='Dependence of the Out-of-Sample Gain in AUC<br>on Individual Crash Episodes'
                            '<br><sup>Each marker removes one episode; dashed line: full sample.<br>Filled marker: p < 0.05 '
                            '(paired block bootstrap); open marker: not significant.</sup>',
                      width=max(440 * len(gains), 900), height=620, paper_bgcolor='white', plot_bgcolor='white',
                      font=dict(color=WF_INK, size=13), margin=dict(l=70, r=30, t=200, b=140))
    path = os.path.join(outdir, filename)
    fig.write_image(path)
    print(f"[plot_loeo] saved {path}")
    return path


def run_loeo(windows_path: str, outdir: str = None, alpha: float = 0.1, n_bootstrap: int = 200,
             block_len: int = None, make_plots: bool = True) -> dict:
    """Leave-one-episode-out from a saved walk_forward_windows.parquet (no rerun of the networks or the models)."""
    windows = pd.read_parquet(windows_path)
    outdir = outdir or os.path.dirname(os.path.abspath(windows_path))
    if block_len is None:
        results = os.path.join(os.path.dirname(os.path.abspath(windows_path)), 'walk_forward_results.json')
        block_len = 1
        if os.path.exists(results):
            with open(results) as fh:
                block_len = int(json.load(fh)['settings'].get('block_len') or 1)
    loeo = leave_one_episode_out(windows, alpha=alpha, n_bootstrap=n_bootstrap, block_len=block_len)
    write_loeo_report(loeo, os.path.join(outdir, 'leave_one_episode_out.md'))
    with open(os.path.join(outdir, 'leave_one_episode_out.json'), 'w') as fh:
        json.dump(loeo, fh, indent=1)
    if make_plots and loeo['episodes']:
        try:
            plot_loeo(loeo, outdir)
        except Exception as exc:                      # a missing browser for the PDF export must not lose the run
            print(f"[run_loeo] WARNING: figure NOT written ({type(exc).__name__}: {str(exc)[:200]})")
    return loeo


def code_provenance() -> dict:
    """md5 of every source file of the pipeline, the command line, the Python version and the time: written into the
    walk-forward report and results so every reported number can be traced to the code that produced it."""
    import hashlib
    import platform
    import sys
    from datetime import datetime, timezone
    root = os.path.dirname(os.path.abspath(__file__))
    code = {}
    for folder in ('', 'NetworkAnalysisTools', 'data_centre'):
        directory = os.path.join(root, folder)
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if name.endswith('.py'):
                with open(os.path.join(directory, name), 'rb') as fh:
                    code[os.path.join(folder, name) if folder else name] = hashlib.md5(fh.read()).hexdigest()
    return {'written': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'command': ' '.join(['python3'] + [os.path.basename(sys.argv[0])] + sys.argv[1:]) if sys.argv else '',
            'python': platform.python_version(), 'code': code}


def run_walk_forward(network_table: pd.DataFrame, crash_labels: pd.Series, intraday_period: int,
                     start_date: str, end_date: str, n_folds: int = 4, oos_frac: float = 0.5, val_frac: float = 0.2,
                     figures_dir: str = None, mc_samples: int = 30, mc_dropout_p=None, validation_kwargs: dict = None,
                     n_bootstrap: int = 1000, glasso_cache_path: str = 'auto', verbose: bool = True,
                     pooled_plots: bool = True, loeo: bool = True, market_returns: pd.Series = None,
                     economic_value: bool = True, settings_extra: dict = None, **pipeline_kwargs) -> dict:
    """
    Expanding-window (walk-forward) evaluation of the PreCrash test: run_pipeline is run once per fold
    with the split of walk_forward_split (model retrained on a growing history, tested on the next
    block), then the test blocks are pooled (pool_walk_forward) and written to
    <figures_dir>/walk_forward_report.md. Each fold's own report goes to <figures_dir>/fold_<k>/.

    The GLASSO fits and the transfer-entropy graphs are computed once and shared by all folds; only
    the model training and the checks are repeated. To keep that affordable, the robustness grid and the
    MC-convergence check are reduced to the reported inference setting in each fold and the ablation
    ladder is skipped (pass validation_kwargs / run_ablation=True to change this); figures are not drawn
    per fold. The POOLED results are saved to <figures_dir>/walk_forward_results.json and, unless
    pooled_plots=False, drawn by plot_walk_forward (six PDFs in <figures_dir>). A failure while drawing
    (e.g. no Chrome for the PDF export) does not lose the run: the saved file can be redrawn later with
    `python main.py --replot <figures_dir>/walk_forward_results.json`.
    Every out-of-sample window is also saved, one row each, to <figures_dir>/walk_forward_windows.parquet
    (fold_windows_frame); the report gets a table of crash episodes per test block (episode_table), and, unless
    loeo=False, the pooled results are recomputed with each crash episode removed in turn
    (leave_one_episode_out.md / .json / walk_forward_loeo.pdf; rerun alone with `--loeo <parquet file>`).
    market_returns: the index return of each hour (stamped at its START); with economic_value=True the alarms are
    turned into a de-risking rule and evaluated (EconomicValue.run_economic_value: economic_value.md / .pdf; rerun
    alone with `--economic_value <parquet file>`).
    settings_extra: further settings written into the report and the results (e.g. the crash definition).
    Other keyword arguments are passed to run_pipeline.
    """
    figures_dir = figures_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    if glasso_cache_path == 'auto':
        glasso_cache_path = os.path.join(figures_dir, 'glasso_fits.pkl')
    vkw = dict(mc_dropout_p_grid=(mc_dropout_p,), n_samples_grid=(mc_samples,), M_values=(mc_samples,))
    vkw.update(validation_kwargs or {})
    pipeline_kwargs.setdefault('make_plots', False)
    crash_state = pipeline_kwargs.get('crash_state')
    model = pipeline_kwargs.pop('network_model_obj', None) or NetworkModel(start_date=start_date, end_date=end_date)
    folds, frames = [], []
    for fold in range(n_folds):
        print("\n" + "#" * 100 + f"\n# WALK-FORWARD FOLD {fold + 1} / {n_folds}\n" + "#" * 100)
        split = functools.partial(walk_forward_split, fold=fold, n_folds=n_folds, val_frac=val_frac, oos_frac=oos_frac)
        res = run_pipeline(network_table=network_table, crash_labels=crash_labels, intraday_period=intraday_period,
                           start_date=start_date, end_date=end_date, val_frac=val_frac, mc_samples=mc_samples,
                           mc_dropout_p=mc_dropout_p, validation_kwargs=vkw, n_bootstrap=n_bootstrap,
                           figures_dir=os.path.join(figures_dir, f'fold_{fold + 1}'), network_model_obj=model,
                           glasso_cache_path=glasso_cache_path, split=lambda n, embargo, s=split: s(n, embargo=embargo),
                           verbose=verbose, **pipeline_kwargs)
        if 'precrash_report' not in res:
            raise RuntimeError(f"walk-forward fold {fold + 1} has an empty test block; use fewer folds.")
        stamps = model.sample_timestamps(model.tgnn_test_loader, which='last_input')
        res.pop('model')                       # the model object is refitted by the next fold
        frames.append(fold_windows_frame(res, stamps, fold, crash_state=crash_state, market_returns=market_returns))
        res['tgnn_tuning'] = {'settings': getattr(model, 'tgnn_tuning', []),
                              'chosen': getattr(model, 'tgnn_chosen_config', None),
                              'seed_val_scores': getattr(model, 'tgnn_seed_scores', [])}
        res.update({'fold': fold, 'n_train': len(model.tgnn_train_indices), 'n_val': len(model.tgnn_val_indices),
                    'n_test': len(model.tgnn_test_indices), 'test_start': str(stamps[0]), 'test_end': str(stamps[-1])})
        folds.append(res)
    first_stamps = pd.DatetimeIndex(frames[0]['timestamp'])
    step = first_stamps.to_series().diff().median() if len(first_stamps) > 1 else pd.Timedelta(hours=1)
    steps_per_day = float(pd.Timedelta(days=1) / step) if step and step > pd.Timedelta(0) else 24.0
    pooled = pool_walk_forward(folds, n_bootstrap=n_bootstrap, steps_per_day=steps_per_day)
    first = folds[0]['precrash_report']['settings']
    settings = {'n_folds': n_folds, 'oos_frac': oos_frac, 'val_frac': val_frac, 'embargo': model.tgnn_embargo,
                'statistic_source': model.statistic_source, 'block_len': int(first['block_len']),
                'te_surrogates': int(first.get('te_surrogates') or 0),
                'te_edge_filter': first.get('te_edge_filter', 'quantile'), 'te_fdr_q': float(first.get('te_fdr_q', 0.05)),
                'te_pvalue_method': first.get('te_pvalue_method', 'empirical'),
                'benchmark_window': first.get('benchmark_window'),
                'benchmark_exclusion': int(first.get('benchmark_exclusion') or 0), 'steps_per_day': steps_per_day,
                **(settings_extra or {})}
    provenance = code_provenance()
    windows = pd.concat(frames, ignore_index=True)
    windows_path = os.path.join(figures_dir, 'walk_forward_windows.parquet')
    os.makedirs(figures_dir, exist_ok=True)
    windows.to_parquet(windows_path, index=False)
    print(f"[run_walk_forward] saved {len(windows)} out-of-sample windows to {windows_path}")
    episodes = episode_table(windows)
    path = write_walk_forward_report(folds, pooled, settings, os.path.join(figures_dir, 'walk_forward_report.md'),
                                     episodes=episodes, windows=windows, provenance=provenance)
    summary = walk_forward_summary(folds, pooled, settings)
    summary['episodes'] = episodes
    # logistic coefficients of every model in every fold (standardised), and a table of the main ones
    summary['coefficients_by_fold'] = {
        str(f['fold'] + 1): {str(k): r.get('coefficients') for k, r in (f.get('incremental_report') or {}).items()
                             if isinstance(r, dict) and r.get('coefficients')} for f in folds}
    write_coefficient_report(summary['coefficients_by_fold'], os.path.join(figures_dir, 'coefficients_by_fold.md'))
    summary['tgnn_tuning'] = {str(f['fold'] + 1): f.get('tgnn_tuning') for f in folds}
    write_tgnn_tuning_report(summary['tgnn_tuning'], windows, os.path.join(figures_dir, 'tgnn_tuning.md'))
    summary['provenance'] = provenance
    ref = windows[['timestamp', 'pool_size', 'centre'] + [c for c in ('pool_post_crash',) if c in windows]].copy() \
        if 'pool_size' in windows else None
    if ref is not None:
        summary['reference_set'] = {'timestamp': [str(t) for t in ref['timestamp']],
                                    **{c: [None if not np.isfinite(v) else round(float(v), 6) for v in ref[c]]
                                       for c in ref.columns if c != 'timestamp'}}
    results_path = os.path.join(figures_dir, 'walk_forward_results.json')
    with open(results_path, 'w') as fh:
        json.dump(summary, fh, indent=1)
    # the size table of the manuscript (rates with their intervals underneath, p-value form, false-alarm runs)
    size_tex = os.path.join(figures_dir, 'walk_forward_size_table.tex')
    with open(size_tex, 'w') as fh:
        fh.write(size_table_to_latex(pooled['size'], pooled.get('calibration'), pooled.get('false_alarms'),
                                     steps_per_day=steps_per_day, block_len=settings['block_len'],
                                     n_boot=first.get('n_block_boot')))
    print(f"[run_walk_forward] saved the size table to {size_tex}")
    print(f"[run_walk_forward] saved pooled results to {results_path}")
    figure_paths = []
    if pooled_plots:
        try:
            figure_paths = plot_walk_forward(summary, figures_dir)
        except Exception as exc:                      # a missing browser for the PDF export must not lose the run
            print(f"[run_walk_forward] WARNING: figures were NOT written ({type(exc).__name__}: {str(exc)[:200]}). "
                  f"The results are saved; redraw with: python main.py --replot {results_path}")
    loeo_result = None
    if loeo:
        try:
            loeo_result = run_loeo(windows_path, outdir=figures_dir, n_bootstrap=min(n_bootstrap, 200),
                                   block_len=settings['block_len'], make_plots=pooled_plots)
        except Exception as exc:                      # the pooled results are saved: LOEO can be rerun on its own
            print(f"[run_walk_forward] WARNING: leave-one-episode-out failed ({type(exc).__name__}: {exc}); rerun "
                  f"with: python main.py --loeo {windows_path}")
    economic = None
    if economic_value and 'ret_next' in windows and windows['ret_next'].notna().any():
        try:
            economic = run_economic_value(windows, outdir=figures_dir, steps_per_day=steps_per_day,
                                          make_plots=pooled_plots)
        except Exception as exc:                      # the pooled results are saved: rerun on its own
            print(f"[run_walk_forward] WARNING: economic evaluation failed ({type(exc).__name__}: {exc}); rerun with: "
                  f"python main.py --economic_value {windows_path}")
    return {'folds': folds, 'pooled': pooled, 'settings': settings, 'report_path': path, 'summary': summary,
            'results_path': results_path, 'figure_paths': figure_paths, 'windows_path': windows_path,
            'episodes': episodes, 'loeo': loeo_result, 'economic_value': economic}


COEFFICIENT_MODELS = ('H', 'state', 'H_plus_state', 'combined', 'combined_plus_state', 'vol', 'H_plus_vol')


def write_coefficient_report(coefs: dict, path: str, models=COEFFICIENT_MODELS) -> str:
    """Standardised logistic coefficients per fold and horizon of the main models (coefficients_by_fold.md)."""
    lines = ["# Logistic coefficients by fold", "",
             "Standardised coefficients (features z-scored on the fitting block of each fold). 𝒯 enters in the "
             "direction of H1 if its coefficient is positive (a negative coefficient on 𝒯 is the opposite of H1).", ""]
    horizons = sorted({k for f in coefs.values() for k in f}, key=lambda x: int(x))
    for k in horizons:
        for m in models:
            rows = [(fold, f[k][m]) for fold, f in coefs.items() if k in f and m in (f[k] or {})]
            if not rows:
                continue
            variables = [v for v in rows[0][1] if v != 'intercept']
            lines += [f"## t+{k}: {m}", "", "| fold | " + " | ".join(variables) + " |",
                      "|---|" + "---|" * len(variables)]
            lines += [f"| {fold} | " + " | ".join(f"{c.get(v, float('nan')):+.3f}" for v in variables) + " |"
                      for fold, c in rows]
            lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[write_coefficient_report] saved {path}")
    return path


def write_tgnn_tuning_report(tuning: dict, windows: pd.DataFrame, path: str) -> str:
    """Per fold: every TGNN setting tried with its validation score, the chosen one, the seeds' validation scores,
    and the out-of-sample AUC of the (averaged) TGNN on the fold's test block (tgnn_tuning.md)."""
    lines = ["# TGNN: settings chosen on the validation block", "",
             "Each fold trains one network per setting on its training block and keeps the setting with the best "
             "validation score; that setting is then trained with every seed and the networks are averaged. "
             "Nothing here uses the test block, except the last column.", ""]
    col = next((c for c in ('prob_fc_h1',) if c in windows), None)
    for fold, t in tuning.items():
        if not t:
            continue
        auc = float('nan')
        if col is not None:
            g = windows[windows['fold'] == int(fold)]
            ok = g[col].notna() & g['y_h1'].notna()
            if ok.any() and g.loc[ok, 'y_h1'].nunique() == 2:
                auc = roc_auc_score(g.loc[ok, 'y_h1'], g.loc[ok, col])
        lines += [f"## Fold {fold}", "", "| lr | encoder / GRU size | graph-loss weight | validation score | epochs |",
                  "|---|---|---|---|---|"]
        for r in t.get('settings') or []:
            c = r['config']
            mark = ' (chosen)' if t.get('chosen') == c else ''
            lines.append(f"| {c['lr']:g} | {c['gnn_hidden_dim']:g} / {c['gru_hidden_dim']:g} | "
                         f"{c['graph_forecast_weight']:g} | {r['val_score']:.4f}{mark} | {r['epochs']} |")
        seeds = t.get('seed_val_scores') or []
        lines += ["", f"Seeds: {len(seeds)}; validation scores " + ", ".join(f"{v:.4f}" for v in seeds)
                  + f". Out-of-sample AUC of the averaged TGNN (logistic on its log-odds, t+1): "
                  + ("n/a" if not np.isfinite(auc) else f"{auc:.3f}") + ".", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[write_tgnn_tuning_report] saved {path}")
    return path


def report_series_coverage(network_table: pd.DataFrame, window_bars: int, graph_freq=None) -> pd.DataFrame:
    """
    Explains which part of the sample can produce a graph. A graph at date t needs EVERY series to be observed on
    all `window_bars` bars before t (NetworkModel.train drops the other dates), so one series that starts late or
    has gaps removes those dates for the whole network. Prints, per calendar year, the graph dates available and
    usable, and the series with the most missing bars; returns the per-series table.
    """
    if not len(network_table):
        return pd.DataFrame()
    present = network_table.notna()
    name = lambda c: ' / '.join(map(str, c)) if isinstance(c, tuple) else str(c)
    first = {name(c): network_table[c].first_valid_index() for c in network_table.columns}
    last = {name(c): network_table[c].last_valid_index() for c in network_table.columns}
    per_series = pd.DataFrame({'first_bar': first, 'last_bar': last,
                               'missing_share': {name(c): 1 - present[c].mean() for c in network_table.columns}})
    complete = present.all(axis=1).astype(float)
    usable = complete.rolling(window=window_bars, closed='left').sum() == window_bars
    on_grid = pd.Series(True, index=network_table.index) if not graph_freq else pd.Series(
        network_table.index == network_table.index.floor(pd.to_timedelta(graph_freq)), index=network_table.index)
    years = network_table.index.year
    print(f"[coverage] a graph needs all {network_table.shape[1]} series on the {window_bars} bars before it:")
    for y in sorted(set(years)):
        m = years == y
        n_grid, n_ok = int(on_grid[m].sum()), int((on_grid & usable)[m].sum())
        miss = (1 - present[m].mean()).sort_values(ascending=False)
        worst = ', '.join(f"{name(c)} {v:.0%}" for c, v in miss.head(3).items() if v > 0.001)
        print(f"[coverage]   {y}: {n_ok} of {n_grid} graph dates usable ({n_ok / max(n_grid, 1):.0%})"
              + (f"; bars missing: {worst}" if worst else "; no series has missing bars"))
    late = per_series[per_series['first_bar'] > network_table.index[0] + pd.Timedelta(days=1)]
    for s_name, r in late.iterrows():
        print(f"[coverage]   {s_name} starts at {r['first_bar']} (sample starts {network_table.index[0]})")
    if int((on_grid & usable).sum()) < 0.9 * int(on_grid.sum()):
        print("[coverage]   NOTE: more than 10% of the graph dates cannot be used. Dropping the series listed above "
              "(or starting the sample when they start) would recover them.")
    return per_series


def wide_network_table(network_table) -> pd.DataFrame:
    """
    DataReader.network_table (one row per asset and bar) -> one column per (asset, feature), one row per bar. The
    market-level SVIX nodes are rows of the pseudo-asset DataProcessing.MARKET_NODE, so they become three columns
    (MARKET_NODE, svix_<d>d) -- once in the graph -- and the empty (asset, feature) pairs are dropped.
    """
    table = network_table.collect().to_pandas() if hasattr(network_table, 'collect') else network_table
    table = table.set_index(['underlying_name', 'timestamp'])
    long = table.stack().reset_index([0, -1]).rename(columns={'level_2': 'features', 0: 'values'})
    wide = pd.pivot(long, columns=['underlying_name', 'features'], values='values').sort_index()
    # a fixed column order: the row order coming out of polars is not deterministic, and the column order enters the
    # graphs' node order and the key of the transfer-entropy cache
    return wide.dropna(axis=1, how='all').sort_index(axis=1)


def crash_definition_kwargs(args) -> dict:
    """The crash-definition options of DataReader from the command line (index, its weights, hold length)."""
    weights = None
    if getattr(args, 'crash_index_weights', None):
        weights = {}
        for item in args.crash_index_weights:
            ticker, _, value = str(item).partition('=')
            if not value:
                raise ValueError(f"--crash_index_weights expects TICKER=WEIGHT pairs (got {item!r})")
            weights[ticker.strip().upper()] = float(value)
    return {'crash_index': getattr(args, 'crash_index', 'equal') or 'equal', 'crash_index_weights': weights,
            'crash_hold_hours': getattr(args, 'crash_hold_hours', None)}


# Settings of the TGNN tried on the validation block of every fold with --tgnn_tune (learning rate, size of the graph
# encoder / GRU, weight of the graph-forecast loss); the default network is lr 1e-4, 32 / 64, weight 1.
TGNN_GRID = [{'lr': lr, 'gnn_hidden_dim': g, 'gru_hidden_dim': r, 'graph_forecast_weight': w}
             for lr in (1e-4, 1e-3) for g, r in ((16, 32), (32, 64)) for w in (0.1, 1.0)]


def te_cache_name(args, window_bars: int) -> str:
    """File name of the transfer-entropy graph cache for these graph settings."""
    edge = args.te_edge_filter if args.te_edge_filter == 'quantile' else \
        f"{args.te_edge_filter}{args.te_fdr_q:g}{'' if args.te_pvalue_method == 'empirical' else '_normal'}"
    lag = int(getattr(args, 'te_lag', 1) or 1)
    block = int(getattr(args, 'te_surrogate_block', 1) or 1)
    # the default settings keep the old file name, so existing caches are reused
    extra = (f"_lag{lag}" if lag != 1 else '') + (f"_block{block}" if block != 1 else '')
    return f"te_graphs_{args.freq}_{args.graph_freq or args.freq}_{window_bars}bars_S{args.te_surrogates}_{edge}{extra}.pkl"


def build_inputs(args, cache_dir: str = None, details: dict = None) -> dict:
    """
    Reads the data for the settings in `args` and returns the keyword arguments of run_pipeline / run_walk_forward.
    details: optional dictionary, filled with the crash definition actually used (calibrated threshold kappa,
    the drawdown it implies and the crash episodes of the whole sample; see crash_episode_stats).
    """
    date_range = pd.date_range(start=args.start_date, end=args.end_date, inclusive='left')
    training_end_date = date_range[int(.7 * (len(date_range)))]
    test_frac = round(1 - ((date_range.get_loc(training_end_date) + 1) / len(date_range)), 2)
    if args.walk_forward_folds:
        # the crash threshold is calibrated on the bars that precede the FIRST test block
        test_frac = args.oos_frac - args.val_frac
    args.test_frac = test_frac          # the single-split run (no walk-forward) needs it in __main__
    # The crash threshold is set on the training share of the sample only, so validation and test
    # labels do not depend on their own data. DataReader prints the threshold, the crash share and
    # the number of crash episodes (the [add_drawdown_dummy] line).
    crash_definition = crash_definition_kwargs(args)
    data_reader_obj = DataReader(target_path=args.target_path, start_date=args.start_date, end_date=args.end_date,
                                 freq=args.freq, crash_share=args.crash_share,
                                 calibration_frac=1 - args.val_frac - test_frac, use_options=args.use_options,
                                 svix_underlyings=getattr(args, 'svix_underlyings', None) or None,
                                 # the SVIX of each option file is computed once and reused by every later run
                                 svix_cache_dir=None if args.no_glasso_cache else os.path.join(
                                     cache_dir or args.figures_dir or 'figures', 'svix_cache'),
                                 n_jobs=args.cpu_count, **crash_definition)
    network_table = wide_network_table(data_reader_obj.network_table)
    # One 0/1 crash-state flag per bar, observable at that bar (volatility-scaled trailing drawdown);
    # the label of a window is the flag one bar after its last input.
    bars_per_day = data_reader_obj.intraday_periods
    expected_bars = len(date_range) * bars_per_day
    spacing = network_table.index.to_series().diff().median() if len(network_table) > 1 else None
    print(f"[main] network table: {network_table.shape[0]} bars x {network_table.shape[1]} series "
          f"({expected_bars} bars expected for {len(date_range)} days at freq={args.freq})"
          + (f", from {network_table.index[0]} to {network_table.index[-1]}, median spacing {spacing}"
             if len(network_table) else "")
          + f"; perpetuals: {'yes' if data_reader_obj._perp_data is not None else 'NO FILES FOUND'}; options: "
          + (f"used ({data_reader_obj.n_option_files} files)" if data_reader_obj._svix is not None else
             f"not used ({data_reader_obj.n_option_files} files found)"))
    if network_table.shape[0] < 0.5 * expected_bars:
        raise ValueError(
            f"The network table has {network_table.shape[0]} bars where about {expected_bars} are expected for "
            f"{args.start_date} to {args.end_date} at freq={args.freq}, so most of the period is missing. Check that "
            f"--target_path ({args.target_path}) holds spot files for every day of the range (pattern "
            f"<target_path>/*/*/spot/<date>), and see the '[main] network table' line above for the dates covered.")
    label_reader_obj = data_reader_obj
    if args.graph_freq and pd.to_timedelta(args.graph_freq) != pd.to_timedelta(args.freq):
        if pd.to_timedelta(args.graph_freq) < pd.to_timedelta(args.freq):
            raise ValueError("--graph_freq must not be finer than --freq")
        # crash flag (and its scaled drawdown) on the graph grid; the network table stays on the fine grid
        label_reader_obj = DataReader(target_path=args.target_path, start_date=args.start_date, end_date=args.end_date,
                                      freq=args.graph_freq, crash_share=args.crash_share,
                                      calibration_frac=1 - args.val_frac - test_frac, **crash_definition)
        graph_grid = network_table.loc[network_table.index == network_table.index.floor(pd.to_timedelta(args.graph_freq))]
    else:
        args.graph_freq, graph_grid = None, network_table
    graphs_per_day = label_reader_obj.intraday_periods
    crash_labels = prepare_crash_labels(label_reader_obj.drawdown['drawdown_dummy'], graph_grid)
    if details is not None:
        cutoff = label_reader_obj.drawdown['drawdown_cutoff'].to_numpy(dtype=float)
        details.update({'crash_share': float(args.crash_share), 'kappa': float(label_reader_obj.kappa),
                        'crash_index': crash_definition['crash_index'],
                        'crash_hold_hours': crash_definition['crash_hold_hours'],
                        # the drawdown a bar must reach to be a crash, median over the sample, in percent
                        'implied_drawdown_pct': float(-100 * np.nanmedian(cutoff)) if np.isfinite(cutoff).any()
                        else float('nan'),
                        **crash_episode_stats(crash_labels)})
    window_bars = int(round(args.window_hours * bars_per_day / 24)) if args.window_hours else args.L * bars_per_day
    usable = len(graph_grid) - int(np.ceil(window_bars * graphs_per_day / bars_per_day)) - args.L
    print(f"[main] {network_table.shape[0]} bars x {network_table.shape[1]} series at freq={args.freq}; one graph per "
          f"{args.graph_freq or args.freq}, each estimated on {window_bars} bars ({window_bars / bars_per_day * 24:.0f} "
          f"hours); sequences of L={args.L} graphs; about {max(usable, 0)} samples after the warm-up; "
          + (f"walk-forward with {args.walk_forward_folds} folds over the last {args.oos_frac:.0%} of the sample"
             if args.walk_forward_folds else
             f"split train/val/test = {1 - args.val_frac - test_frac:.2f}/{args.val_frac:.2f}/{test_frac:.2f}"))
    if window_bars < 100:
        raise ValueError(f"Each graph would be estimated on {window_bars} bars, too few for transfer entropy between "
                         f"{network_table.shape[1]} series. Use a longer --window_hours or a finer --freq.")
    if usable < 0.5 * len(graph_grid):
        raise ValueError(f"Only {len(graph_grid)} of the {network_table.shape[0]} bars fall on the "
                         f"{args.graph_freq or args.freq} graph grid, and the estimation window of {window_bars} bars "
                         f"plus L={args.L} leaves {max(usable, 0)} usable graphs -- fewer than half. Either the sample "
                         f"is too short, the bar timestamps are not aligned to the graph grid (see the median spacing "
                         f"in the '[main] network table' line), or --window_hours / --L are too large.")
    report_series_coverage(network_table, window_bars, args.graph_freq)
    default_graphs = not (args.graph_freq or args.window_hours or args.te_surrogates)
    figures_dir = args.figures_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    cache_dir = cache_dir or figures_dir
    # the GLASSO fits depend on the bars and the window, so each configuration gets its own cache file
    cache_name = 'glasso_fits.pkl' if default_graphs or not (args.graph_freq or args.window_hours) else \
        f"glasso_fits_{args.freq}_{args.graph_freq or args.freq}_{window_bars}bars.pkl"
    common = dict(network_table=network_table, crash_labels=crash_labels,
                  intraday_period=bars_per_day, start_date=args.start_date,
                  end_date=args.end_date, L=args.L, cpu_count=args.cpu_count, val_frac=args.val_frac,
                  horizons_steps=tuple(args.horizons_steps),
                  alpha_levels=tuple(args.alpha_levels), make_plots=not args.no_plots, figures_dir=figures_dir,
                  glasso_cache_path=None if args.no_glasso_cache else os.path.join(cache_dir, cache_name),
                  window_bars=window_bars, graph_freq=args.graph_freq, te_surrogates=args.te_surrogates,
                  te_edge_filter=args.te_edge_filter, te_fdr_q=args.te_fdr_q, te_pvalue_method=args.te_pvalue_method,
                  te_lag=int(getattr(args, 'te_lag', 1) or 1),
                  te_surrogate_block=int(getattr(args, 'te_surrogate_block', 1) or 1),
                  tgnn_grid=TGNN_GRID if getattr(args, 'tgnn_tune', False) else None,
                  tgnn_seeds=int(getattr(args, 'tgnn_seeds', 1) or 1),
                  # the transfer-entropy graphs depend on the bars, the window and the edge test, not on the labels
                  te_cache_path=None if args.no_glasso_cache else os.path.join(cache_dir, te_cache_name(args, window_bars)),
                  statistic_source='observed', entropy_top_k=args.entropy_top_k,
                  benchmark_window=int(round(args.benchmark_window_days * graphs_per_day)) or None,
                  benchmark_exclusion=int(round((getattr(args, 'benchmark_exclusion_hours', 0) or 0)
                                                * graphs_per_day / 24)),
                  crash_state=label_reader_obj.drawdown[['scaled_drawdown', 'realised_volatility']],
                  use_tgnn=not getattr(args, 'skip_tgnn', False))
    onset_max = getattr(args, 'onset_max_drawdown', None)
    if onset_max:
        # an onset counts only from a calm market: scaled drawdown above -c * kappa (the crash state is <= -kappa)
        scaled = label_reader_obj.drawdown['scaled_drawdown']
        common['onset_calm'] = (scaled > -float(onset_max) * float(label_reader_obj.kappa)) & scaled.notna()
        print(f"[main] calm onsets: a window counts towards power and the incremental-value test only if its scaled "
              f"drawdown is above -{onset_max:g} kappa = {-float(onset_max) * label_reader_obj.kappa:.3f} "
              f"({float(common['onset_calm'].mean()):.1%} of the bars)")
    if getattr(args, 'skip_tgnn', False):
        common['n_epochs'] = 1
    if details is not None:
        details['market_returns'] = label_reader_obj.drawdown['market_returns']
        details['onset_max_drawdown'] = float(onset_max) if onset_max else None
    return common


def walk_forward_extras(args, details: dict) -> dict:
    """The arguments of run_walk_forward that come from build_inputs' `details` rather than run_pipeline's."""
    extra = {'market_returns': details.get('market_returns')}
    settings = {key: details[key] for key in ('crash_share', 'kappa', 'onset_max_drawdown') if details.get(key) is not None}
    if settings:
        extra['settings_extra'] = settings
    return extra


# One design choice changed at a time. A variant equal to the baseline (e.g. 'edge test: per-edge quantile' when the
# baseline already uses it) simply reproduces the baseline row.
ROBUSTNESS_VARIANTS = [('baseline', {}),
                       ('benchmark 15 days', {'benchmark_window_days': 15}),
                       ('benchmark 60 days', {'benchmark_window_days': 60}),
                       ('crash share 5%', {'crash_share': 0.05}),
                       ('crash share 15%', {'crash_share': 0.15}),
                       ('crash index BTC only', {'crash_index': 'btc'}),
                       ('crash hold 3 hours', {'crash_hold_hours': 3}),
                       ('crash hold 12 hours', {'crash_hold_hours': 12}),
                       ('noise floor 100 shuffles', {'te_surrogates': 100}),
                       ('edge test: per-edge quantile', {'te_edge_filter': 'quantile'}),
                       ('edge test: per-edge quantile, 20 shuffles (original)', {'te_edge_filter': 'quantile',
                                                                                 'te_surrogates': 20}),
                       ('window 12 hours', {'window_hours': 12}),
                       ('window 48 hours', {'window_hours': 48}),
                       # onsets from a calm market only: the drawdown cannot predict them mechanically
                       ('calm onsets (drawdown above -kappa/2)', {'onset_max_drawdown': 0.5}),
                       ('reference set without the day after a crash', {'benchmark_exclusion_hours': 24}),
                       ('no option nodes', {'use_options': False}),
                       # network design (referee): TE lag of 15 minutes, a looser edge test, and surrogates that keep
                       # the persistence of the source
                       ('TE lag 15 minutes', {'te_lag': 3}),
                       ('edge test FDR 10%', {'te_fdr_q': 0.10}),
                       ('block surrogates (12 bars)', {'te_surrogate_block': 12})]


def robustness_row(name: str, summary: dict) -> dict:
    """The headline numbers of one walk-forward run."""
    horizons = summary['settings']['horizons']
    size = summary['size'].get('0.05')
    row = {'variant': name, 'n_windows': summary['n_windows'], 'size_5': size and size['size'],
           'size_5_ci': size and size['ci'], 'by_horizon': {}}
    for k in horizons:
        p = (summary['power'].get('0.1') or {}).get(str(k))
        inc = summary['incremental'].get(str(k)) or {}
        gain = (inc.get('increments') or {}).get('T | rho')
        gain_dd = (inc.get('increments') or {}).get('T | drawdown')
        row['by_horizon'][str(k)] = {
            'onsets': p and p['n_episodes'], 'power_10': p and p['power'], 'fpr_10': p and p['false_positive_rate'],
            'auc_T': summary['auc_T'].get(str(k)), 'auc_rho': (inc.get('auc') or {}).get('rho'),
            'auc_drawdown': (inc.get('auc') or {}).get('drawdown'),
            'gain_T_over_drawdown': gain_dd and gain_dd['delta_auc'], 'p_drawdown': gain_dd and gain_dd['p'],
            'gain_T_over_rho': gain and gain['delta_auc'], 'p': gain and gain['p']}
    return row


def write_robustness_report(rows: list, path: str) -> str:
    f = lambda x, s='.3f': 'n/a' if x is None else format(x, s)
    lines = ["# Crash test -- robustness to the design choices", "",
             "Each row repeats the full walk-forward evaluation with ONE setting changed from the baseline. Every "
             "row that was run is reported.", "",
             "## Size at the 5% level", "", "| variant | test windows | size | 95% CI |", "|---|---|---|---|"]
    for r in rows:
        ci = r['size_5_ci']
        lines.append(f"| {r['variant']} | {r['n_windows']} | {f(r['size_5'])} | "
                     + (f"[{f(ci[0])}, {f(ci[1])}]" if ci else 'n/a') + " |")
    for k in rows[0]['by_horizon']:
        lines += ["", f"## Horizon t+{k}", "",
                  "| variant | crash episodes | power at 10% | false-positive rate | AUC of 𝒯 | AUC of drawdown | "
                  "AUC of ρ | gain of 𝒯 added to drawdown | p-value | gain of 𝒯 added to ρ | p-value |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            h = r['by_horizon'].get(k, {})
            lines.append(f"| {r['variant']} | {h.get('onsets', 'n/a')} | {f(h.get('power_10'))} | {f(h.get('fpr_10'))} | "
                         f"{f(h.get('auc_T'))} | {f(h.get('auc_drawdown'))} | {f(h.get('auc_rho'))} | "
                         f"{f(h.get('gain_T_over_drawdown'), '+.3f')} | {f(h.get('p_drawdown'))} | "
                         f"{f(h.get('gain_T_over_rho'), '+.3f')} | {f(h.get('p'))} |")
    lines += ["", "Changing the crash share changes which dates are crashes, and the calm-onset row changes which "
              "onsets are scored, so those rows answer a slightly different question from the baseline. The p-values "
              "are not adjusted for the number of rows."]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[write_robustness_report] saved {path}")
    export_latex(path)                     # the same tables in LaTeX, next to the report
    return path


def robustness_variants(args, variants=None) -> list:
    """The variants run by run_robustness: ROBUSTNESS_VARIANTS, plus the weighted crash index when its weights were
    given on the command line (it cannot run without them)."""
    variants = list(variants or ROBUSTNESS_VARIANTS)
    if getattr(args, 'crash_index_weights', None) and getattr(args, 'crash_index', 'equal') != 'weighted':
        variants.append(('crash index weighted', {'crash_index': 'weighted'}))
    wanted = getattr(args, 'robustness_variants', None)
    if wanted:
        # keep the baseline and every variant whose name contains one of the requested strings (case-insensitive)
        keys = [w.lower() for w in wanted]
        variants = [(n, o) for n, o in variants if n == 'baseline' or any(k in n.lower() for k in keys)]
        print(f"[robustness] running {len(variants)} variants: " + "; ".join(n for n, _ in variants))
    return variants


def run_robustness(args, variants=None, n_epochs: int = 1) -> list:
    """
    Reruns the walk-forward evaluation once per entry of ROBUSTNESS_VARIANTS and writes
    <figures_dir>/robustness/robustness_report.md (rewritten after every variant, so a stopped run keeps its rows).
    With the observed statistic no trained model enters the numbers of the table, so the model is trained for
    `n_epochs` epochs only. The GLASSO fits are cached in <figures_dir>/robustness and reused where the window is
    the same.
    """
    import copy
    base = args.figures_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    root = os.path.join(base, 'robustness')
    rows = []
    # rows of earlier robustness runs in the same folder are kept (a variant run again replaces its old row), so
    # separate jobs (e.g. stages review and design of run_experiments.sh) add up to one report
    earlier, results_file = [], os.path.join(root, 'robustness_results.json')
    if os.path.exists(results_file):
        try:
            with open(results_file) as fh:
                earlier = json.load(fh)
        except (OSError, ValueError):
            earlier = []
    merged = lambda: [r for r in rows if r['variant'] == 'baseline'] + \
        [r for r in earlier if r['variant'] not in {x['variant'] for x in rows}] + \
        [r for r in rows if r['variant'] != 'baseline']
    for name, overrides in robustness_variants(args, variants):
        print("\n" + "=" * 100 + f"\n= ROBUSTNESS: {name}\n" + "=" * 100)
        a = copy.copy(args)
        for key, value in overrides.items():
            setattr(a, key, value)
        a.figures_dir = os.path.join(root, name.replace(' ', '_').replace('%', 'pct').replace(':', '').replace(',', ''))
        try:
            common = build_inputs(a, cache_dir=root)
            common.pop('make_plots')
            if n_epochs:
                common['n_epochs'] = n_epochs
            out = run_walk_forward(pooled_plots=False, n_folds=a.walk_forward_folds or 4, oos_frac=a.oos_frac, **common)
            rows.append(robustness_row(name, out['summary']))
        except Exception as exc:
            print(f"[run_robustness] {name} FAILED: {type(exc).__name__}: {exc}")
            continue
        all_rows = merged()
        write_robustness_report(all_rows, os.path.join(root, 'robustness_report.md'))
        with open(results_file, 'w') as fh:
            json.dump(all_rows, fh, indent=1)
    return rows


# ======================================================================================================================
# Sensitivity to the crash share (the hyperparameter that defines the crash state)
# ======================================================================================================================

CRASH_SHARE_GRID = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20)


def crash_episode_stats(labels: pd.Series) -> dict:
    """
    Crash episodes of a 0/1 crash-state series on the graph grid: an episode is a run of consecutive crash
    observations. Returns the number of episodes, the share of observations in the crash state and the
    duration of the episodes in observations (mean, median, max).
    """
    x = pd.Series(labels).dropna().astype(int).to_numpy()
    if len(x) == 0:
        return {'n_obs': 0, 'crash_share_realised': float('nan'), 'n_episodes': 0, 'duration_mean': float('nan'),
                'duration_median': float('nan'), 'duration_max': float('nan')}
    padded = np.r_[0, x, 0]
    starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
    durations = ends - starts
    return {'n_obs': int(len(x)), 'crash_share_realised': float(x.mean()), 'n_episodes': int(len(durations)),
            'duration_mean': float(durations.mean()) if len(durations) else float('nan'),
            'duration_median': float(np.median(durations)) if len(durations) else float('nan'),
            'duration_max': float(durations.max()) if len(durations) else float('nan')}


SENSITIVITY_GAINS = (('T', 'drawdown'), ('T', 'rho'), ('T', 'TGNN'), ('rho', 'T'), ('TGNN', 'T'))


def sensitivity_row(details: dict, summary: dict) -> dict:
    """The numbers of one crash share: its definition (details from build_inputs) and the walk-forward results."""
    horizons = [str(k) for k in summary['settings']['horizons']]
    size = summary['size'].get('0.05') or {}
    row = {**details, 'n_windows': summary['n_windows'], 'size_5': size.get('size'), 'size_5_ci': size.get('ci'),
           'by_horizon': {}}
    for k in horizons:
        p = (summary['power'].get('0.1') or {}).get(k) or {}
        inc = summary['incremental'].get(k) or {}
        increments = inc.get('increments') or {}
        row['by_horizon'][k] = {
            'oos_episodes': p.get('n_episodes'), 'power_10': p.get('power'), 'power_10_ci': p.get('ci'),
            'fpr_10': p.get('false_positive_rate'), 'auc_T': summary['auc_T'].get(k),
            'auc': {m: (inc.get('auc') or {}).get(m) for m in ('rho', 'TGNN', 'volatility', 'drawdown')},
            'gains': {f'{a} | {g}': increments.get(f'{a} | {g}') for a, g in SENSITIVITY_GAINS}}
    return row


def write_sensitivity_report(rows: list, path: str) -> str:
    f = lambda x, s='.3f': 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, s)
    pct = lambda x: f(100 * x, '.1f') + '%' if x is not None else 'n/a'
    gain = lambda d: 'n/a' if not d or d.get('delta_auc') is None else \
        f"{d['delta_auc']:+.3f} (p={f(d.get('p'))})"
    lines = ["# Crash test -- sensitivity to the crash share", "",
             "The crash share sets the threshold kappa of the volatility-scaled drawdown that defines the crash state: "
             "kappa is calibrated so that this share of the calibration period is in the crash state, then held "
             "fixed. Each row repeats the full walk-forward evaluation with a different share; nothing else changes. "
             "A smaller share means rarer and more severe crashes. The share also decides which windows are normal, "
             "so it changes the reference set and the critical values of the test, not only the target.", "",
             "## Crash definition", "",
             "| crash share | kappa | implied 24h drawdown (median) | crash episodes (whole sample) | "
             "median duration (h) | mean duration (h) | longest (h) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {pct(r['crash_share'])} | {f(r.get('kappa'), '.2f')} | {f(r.get('implied_drawdown_pct'), '.2f')}% | "
                     f"{r.get('n_episodes', 'n/a')} | {f(r.get('duration_median'), '.1f')} | "
                     f"{f(r.get('duration_mean'), '.1f')} | {f(r.get('duration_max'), '.0f')} |")
    lines += ["", "## Size at the 5% level", "", "| crash share | test windows | size | 95% CI |", "|---|---|---|---|"]
    for r in rows:
        ci = r.get('size_5_ci')
        lines.append(f"| {pct(r['crash_share'])} | {r['n_windows']} | {f(r.get('size_5'))} | "
                     + (f"[{f(ci[0])}, {f(ci[1])}]" if ci else 'n/a') + " |")
    for k in rows[0]['by_horizon']:
        lines += ["", f"## Horizon t+{k}", "",
                  f"| crash share | out-of-sample episodes | power at 10% (95% CI) | false-positive rate | AUC of {T_TEXT} | "
                  f"AUC of drawdown | AUC of {RHO_TEXT} | AUC of TGNN | {T_TEXT} added to drawdown | "
                  f"{T_TEXT} added to {RHO_TEXT} | {T_TEXT} added to TGNN | "
                  f"{RHO_TEXT} added to {T_TEXT} | TGNN added to {T_TEXT} |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            h = r['by_horizon'].get(k, {})
            ci = h.get('power_10_ci')
            g = h.get('gains') or {}
            lines.append(f"| {pct(r['crash_share'])} | {h.get('oos_episodes', 'n/a')} | {f(h.get('power_10'))}"
                         + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else '') + f" | {f(h.get('fpr_10'))} | "
                         f"{f(h.get('auc_T'))} | {f((h.get('auc') or {}).get('drawdown'))} | "
                         f"{f((h.get('auc') or {}).get('rho'))} | {f((h.get('auc') or {}).get('TGNN'))} | "
                         + " | ".join(gain(g.get(f'{a} | {b}')) for a, b in SENSITIVITY_GAINS) + " |")
    lines += ["", "Gains are out-of-sample changes in AUC with one-sided paired block-bootstrap p-values, not adjusted "
              "for the number of shares. The crash share was not chosen on these results."]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[write_sensitivity_report] saved {path}")
    try:                                   # hand-designed LaTeX table: crash shares as columns, panels as rows
        tex = os.path.splitext(path)[0] + '.tex'
        with open(tex, 'w') as fh:
            fh.write(sensitivity_to_latex(rows))
        print(f"[write_sensitivity_report] saved {tex}")
    except Exception as exc:
        print(f"[write_sensitivity_report] WARNING: no LaTeX table ({type(exc).__name__}: {exc})")
    return path


def plot_crash_share_sensitivity(rows: list, outdir: str, baseline: float = 0.10,
                                 filename: str = 'crash_share_sensitivity.pdf') -> str:
    """
    crash_share_sensitivity.pdf, four panels against the crash share (in %), the baseline marked by a dotted line:
      (a) crash episodes in the whole sample and in the pooled test blocks, with kappa written above the points
      (b) empirical size at the 5% level (95% block-bootstrap interval) against the nominal level
      (c) power at the 10% level for the first two horizons (95% episode-bootstrap interval) and the false-alarm rate
      (d) gain in AUC from adding T to rho and to the TGNN at the first two horizons; filled marker: p < 0.05
    """
    from plotly.subplots import make_subplots
    os.makedirs(outdir, exist_ok=True)
    rows = sorted(rows, key=lambda r: r['crash_share'])
    x = [100 * r['crash_share'] for r in rows]
    horizons = list(rows[0]['by_horizon'])[:2]
    dashes = ['solid', 'dash']
    val = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v

    def err(values, cis):
        ok = [v is not None and c is not None for v, c in zip(values, cis)]
        return dict(type='data', array=[c[1] - v if o else 0 for v, c, o in zip(values, cis, ok)],
                    arrayminus=[v - c[0] if o else 0 for v, c, o in zip(values, cis, ok)], thickness=1.2, width=4)

    fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.1, vertical_spacing=0.17,
                        subplot_titles=['(a) Number of Crash Episodes', '(b) Empirical Size at the 5% Level',
                                        '(c) Power and False-Alarm Rate at the 10% Level',
                                        f'(d) Gain in AUC from Adding {T_HTML}'])
    # (a) episodes
    whole = [r.get('n_episodes') for r in rows]
    fig.add_trace(go.Scatter(x=x, y=whole, mode='lines+markers+text', name='Episodes, whole sample',
                             line=dict(color=WF_INK, width=2), marker=dict(size=8, color=WF_INK),
                             text=[f"κ={r['kappa']:.2f}" if r.get('kappa') is not None else '' for r in rows],
                             textposition='top center', textfont=dict(size=10, color=WF_MUTED)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=[r['by_horizon'][horizons[0]].get('oos_episodes') for r in rows],
                             mode='lines+markers', name=f'Episodes, pooled test blocks (t+{horizons[0]} onsets)',
                             line=dict(color=WF_MUTED, width=2, dash='dash'),
                             marker=dict(size=8, symbol='square', color=WF_MUTED)), row=1, col=1)
    fig.update_yaxes(title_text='Episodes', rangemode='tozero', row=1, col=1)
    # (b) size
    size = [val(r.get('size_5')) for r in rows]
    fig.add_trace(go.Scatter(x=x, y=size, mode='lines+markers', name='Empirical size (95% interval)',
                             line=dict(color=WF_COLOURS['T'], width=2), marker=dict(size=8, color=WF_COLOURS['T']),
                             error_y={**err(size, [r.get('size_5_ci') for r in rows]), 'color': WF_COLOURS['T']}),
                  row=1, col=2)
    fig.add_hline(y=0.05, line=dict(color=WF_INK, width=1), row=1, col=2)
    fig.update_yaxes(title_text='Rejection rate', rangemode='tozero', row=1, col=2)
    # (c) power and false alarms
    for dash, k in zip(dashes, horizons):
        p = [val(r['by_horizon'][k].get('power_10')) for r in rows]
        fig.add_trace(go.Scatter(x=x, y=p, mode='lines+markers', name=f'Power at t+{k} (95% interval)',
                                 line=dict(color=WF_COLOURS['T'], width=2, dash=dash),
                                 marker=dict(size=8, color=WF_COLOURS['T']),
                                 error_y={**err(p, [r['by_horizon'][k].get('power_10_ci') for r in rows]),
                                          'color': WF_COLOURS['T']}), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=[val(r['by_horizon'][horizons[0]].get('fpr_10')) for r in rows], mode='lines+markers',
                             name=f'False-alarm rate at t+{horizons[0]}', line=dict(color=WF_MUTED, width=2, dash='dot'),
                             marker=dict(size=7, symbol='square', color=WF_MUTED)), row=2, col=1)
    fig.update_yaxes(title_text='Rejection rate', rangemode='tozero', row=2, col=1)
    # (d) gains of T over its competitors
    for given in ('drawdown', 'rho', 'TGNN'):
        for dash, k in zip(dashes, horizons):
            res = [(r['by_horizon'][k].get('gains') or {}).get(f'T | {given}') for r in rows]
            if not any(res):
                continue
            y = [None if d is None else val(d.get('delta_auc')) for d in res]
            sig = [d is not None and d.get('p') is not None and np.isfinite(d['p']) and d['p'] < 0.05 for d in res]
            colour = WF_COLOURS[given]
            fig.add_trace(go.Scatter(x=x, y=y, mode='lines+markers', name=f"{display_increment('T', given)}, t+{k}",
                                     line=dict(color=colour, width=2, dash=dash),
                                     marker=dict(size=9, color=[colour if s else 'white' for s in sig],
                                                 line=dict(color=colour, width=2))), row=2, col=2)
    fig.add_hline(y=0, line=dict(color=WF_INK, width=1), row=2, col=2)
    fig.update_yaxes(title_text='Gain in AUC', row=2, col=2)
    for r_, c_ in ((1, 1), (1, 2), (2, 1), (2, 2)):
        fig.add_vline(x=100 * baseline, line=dict(color=WF_MUTED, width=1, dash='dot'), row=r_, col=c_)
        fig.update_xaxes(title_text='Crash share (%)', tickvals=x, ticktext=[f'{v:g}' for v in x], row=r_, col=c_)
    fig.update_xaxes(showline=True, linecolor=WF_MUTED, showgrid=False, ticks='outside', tickcolor=WF_MUTED)
    fig.update_yaxes(showline=False, showgrid=True, gridcolor=WF_GRID, zeroline=False)
    fig.update_layout(title=f'Sensitivity of the Results to the Crash Share'
                            f'<br><sup>Dotted vertical line: baseline share ({100 * baseline:g}%). Panel (d): filled '
                            f'marker p < 0.05 (paired block bootstrap), open marker not significant.</sup>',
                      width=1100, height=900, paper_bgcolor='white', plot_bgcolor='white',
                      font=dict(color=WF_INK, size=13), margin=dict(l=70, r=30, t=110, b=60),
                      legend=dict(orientation='h', yanchor='top', y=-0.1, x=0))
    path = os.path.join(outdir, filename)
    fig.write_image(path)
    print(f"[plot_crash_share_sensitivity] saved {path}")
    return path


def run_crash_share_sensitivity(args, shares=CRASH_SHARE_GRID, n_epochs: int = None, make_plots: bool = True) -> list:
    """
    Repeats the full walk-forward evaluation for every crash share in `shares` and writes, to
    <figures_dir>/crash_share_sensitivity/: crash_share_report.md, crash_share_results.json (both rewritten after
    every share, so a stopped run keeps its rows) and crash_share_sensitivity.pdf. Each share's own walk-forward
    report is in a subfolder.
    The networks do not depend on the crash labels, so the GLASSO fits of the main run (in <figures_dir>) are reused.
    n_epochs: TGNN training epochs (default: config.N_EPOCHS). The TGNN is a competitor in panel (d), so it is
    trained in full unless asked otherwise.
    """
    import copy
    base = args.figures_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    root = os.path.join(base, 'crash_share_sensitivity')
    rows = []
    for share in sorted(float(s) for s in shares):
        name = f'crash share {100 * share:g}%'
        print("\n" + "=" * 100 + f"\n= SENSITIVITY: {name}\n" + "=" * 100)
        a = copy.copy(args)
        a.crash_share = share
        a.figures_dir = os.path.join(root, f'share_{100 * share:g}pct'.replace('.', 'p'))
        try:
            details = {}
            common = build_inputs(a, cache_dir=base, details=details)
            details.pop('market_returns', None)            # not needed per share, and not JSON
            common.pop('make_plots')
            if n_epochs:
                common['n_epochs'] = n_epochs
            out = run_walk_forward(pooled_plots=False, n_folds=a.walk_forward_folds or 4, oos_frac=a.oos_frac, **common)
            rows.append(sensitivity_row(details, out['summary']))
        except Exception as exc:
            print(f"[run_crash_share_sensitivity] {name} FAILED: {type(exc).__name__}: {exc}")
            continue
        write_sensitivity_report(rows, os.path.join(root, 'crash_share_report.md'))
        with open(os.path.join(root, 'crash_share_results.json'), 'w') as fh:
            json.dump({'baseline': float(args.crash_share), 'rows': rows}, fh, indent=1)
    if rows and make_plots:
        try:
            plot_crash_share_sensitivity(rows, root, baseline=args.crash_share)
        except Exception as exc:                      # a missing browser for the PDF export must not lose the run
            print(f"[run_crash_share_sensitivity] WARNING: figure NOT written ({type(exc).__name__}: {str(exc)[:200]}). "
                  f"Redraw with: python main.py --replot_sensitivity {os.path.join(root, 'crash_share_results.json')}")
    return rows


# ======================================================================================================================
# Choice of the number of shuffles and of the edge test
# ======================================================================================================================

SURROGATE_GRID = (20, 100, 500, 1000)
EDGE_TESTS = (('quantile', 'empirical'), ('fdr', 'empirical'), ('fdr', 'normal'))


def _stability_hour(network_table: pd.DataFrame, ts, window_bars: int, grid, tests, fdr_q: float) -> dict:
    """Transfer-entropy graphs of one hour under every (shuffles, edge test) setting."""
    out = {}
    for edge_filter, pvalue_method in tests:
        for S in grid:
            try:
                te, _ = NetworkModel._te_matrix_for_timestamp(network_table, ts, lookback_periods=window_bars,
                                                              n_surrogates=S, edge_filter=edge_filter, fdr_q=fdr_q,
                                                              pvalue_method=pvalue_method)
            except ValueError:
                te = None
            out[(edge_filter, pvalue_method, S)] = te
    return out


def run_surrogate_stability(args, surrogate_grid=SURROGATE_GRID, n_hours: int = 200, seed: int = 0) -> list:
    """
    How many shuffles does the noise floor need? On `n_hours` randomly drawn hours of the real data, rebuilds the
    graph with every number of shuffles in `surrogate_grid` and every edge test in EDGE_TESTS, and compares each
    with the graph built with the most shuffles under the same test: number of edges, graph entropy, correlation of
    the entropy with the reference, and the overlap (Jaccard index) of the edge sets. Writes
    <figures_dir>/surrogate_stability/surrogate_stability.md and .json.
    """
    common = build_inputs(args)
    network_table, window_bars = common['network_table'], common['window_bars']
    step = pd.to_timedelta(args.graph_freq or args.freq)
    stamps = network_table.index[network_table.index == network_table.index.floor(step)]
    stamps = stamps[network_table.index.get_indexer(stamps) >= window_bars]
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(stamps), size=min(n_hours, len(stamps)), replace=False))
    grid = sorted(int(S) for S in surrogate_grid)
    print(f"[surrogate_stability] {len(chosen)} hours x {len(grid)} shuffle counts x {len(EDGE_TESTS)} edge tests")
    from joblib import Parallel, delayed
    graphs = Parallel(n_jobs=args.cpu_count)(
        delayed(_stability_hour)(network_table, stamps[i], window_bars, grid, EDGE_TESTS, args.te_fdr_q) for i in chosen)
    top_k = args.entropy_top_k or None
    rows = []
    for edge_filter, pvalue_method in EDGE_TESTS:
        ref_S = grid[-1]
        for S in grid:
            n_edges, H, H_ref, jac = [], [], [], []
            for g in graphs:
                te, ref = g[(edge_filter, pvalue_method, S)], g[(edge_filter, pvalue_method, ref_S)]
                if te is None or ref is None:
                    continue
                a, b = te > 0, ref > 0
                np.fill_diagonal(a, False)
                np.fill_diagonal(b, False)
                n_edges.append(int(a.sum()))
                H.append(graph_entropy(te, top_k=top_k, normalise='size'))
                H_ref.append(graph_entropy(ref, top_k=top_k, normalise='size'))
                union = int((a | b).sum())
                jac.append(float((a & b).sum() / union) if union else 1.0)
            H, H_ref = np.asarray(H, dtype=float), np.asarray(H_ref, dtype=float)
            ok = np.isfinite(H) & np.isfinite(H_ref)
            rows.append({'edge_filter': edge_filter, 'pvalue_method': pvalue_method, 'n_surrogates': S,
                         'reference_surrogates': ref_S, 'n_hours': len(n_edges),
                         'mean_edges': float(np.mean(n_edges)) if n_edges else None,
                         'share_empty_graphs': float(np.mean(np.asarray(n_edges) == 0)) if n_edges else None,
                         'mean_entropy': float(np.nanmean(H)) if np.isfinite(H).any() else None,
                         'corr_entropy_with_reference': float(np.corrcoef(H[ok], H_ref[ok])[0, 1])
                         if ok.sum() > 2 and np.std(H[ok]) > 0 and np.std(H_ref[ok]) > 0 else None,
                         'mean_jaccard_with_reference': float(np.mean(jac)) if jac else None})
            print(f"[surrogate_stability] {edge_filter} ({pvalue_method}), S={S}: {rows[-1]['mean_edges']} edges per "
                  f"graph, corr of entropy with S={ref_S}: {rows[-1]['corr_entropy_with_reference']}")
    outdir = os.path.join(args.figures_dir or 'figures', 'surrogate_stability')
    os.makedirs(outdir, exist_ok=True)
    f = lambda x, s='.3f': 'n/a' if x is None else format(x, s)
    n_nodes = network_table.shape[1]
    lines = ["# Noise floor -- stability in the number of shuffles", "",
             f"{rows[0]['n_hours']} randomly drawn hours; graphs of {n_nodes} series ({n_nodes * (n_nodes - 1)} possible "
             f"edges), each rebuilt with every number of shuffles and compared with the graph built with "
             f"{grid[-1]} shuffles under the same edge test. Edge test level {args.te_fdr_q:g} for fdr.", "",
             "| edge test | p-values | shuffles | edges per graph | empty graphs | mean entropy | "
             f"corr. of entropy with {grid[-1]} shuffles | edge overlap (Jaccard) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['edge_filter']} | {r['pvalue_method']} | {r['n_surrogates']} | {f(r['mean_edges'], '.1f')} | "
                     f"{f(r['share_empty_graphs'], '.1%')} | {f(r['mean_entropy'])} | "
                     f"{f(r['corr_entropy_with_reference'])} | {f(r['mean_jaccard_with_reference'])} |")
    lines += ["", "Choose the smallest number of shuffles whose entropy is (almost) perfectly correlated with the "
              "reference and whose edge sets overlap with it closely. With empirical p-values, fdr can only keep edges "
              "once 1 / (shuffles + 1) is small compared with the level divided by the number of edges.", ""]
    with open(os.path.join(outdir, 'surrogate_stability.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    with open(os.path.join(outdir, 'surrogate_stability.json'), 'w') as fh:
        json.dump(rows, fh, indent=1)
    print(f"[surrogate_stability] saved {os.path.join(outdir, 'surrogate_stability.md')}")
    export_latex(os.path.join(outdir, 'surrogate_stability.md'))
    return rows


def run_null_network(args, n_windows: int = 200) -> list:
    """Graph-level false-positive rate of the edge tests on independent series (SimulationStudy.null_edge_rates)."""
    n_obs = int(round((args.window_hours or 24) * pd.to_timedelta('1h') / pd.to_timedelta(args.freq)))
    S = max(int(args.te_surrogates or 20), 20)
    configs = [{'n_surrogates': 20, 'edge_filter': 'quantile'},
               {'n_surrogates': S, 'edge_filter': 'quantile'},
               {'n_surrogates': max(S, 1000), 'edge_filter': 'fdr', 'fdr_q': args.te_fdr_q},
               {'n_surrogates': S, 'edge_filter': 'fdr', 'fdr_q': args.te_fdr_q, 'pvalue_method': 'normal'},
               {'n_surrogates': max(S, 1000), 'edge_filter': 'bonferroni', 'fdr_q': args.te_fdr_q}]
    # the baseline test with surrogates that keep the source's persistence (blocks of one hour)
    configs.append({'n_surrogates': max(S, 1000), 'edge_filter': 'fdr', 'fdr_q': args.te_fdr_q, 'surrogate_block': 12})
    configs = [c for i, c in enumerate(configs) if c not in configs[:i]]
    rows = null_edge_rates(configs, n_nodes=args.null_n_nodes, n_obs=n_obs, n_windows=n_windows,
                           phis=tuple(getattr(args, 'null_phis', None) or (0.0, 0.5)), n_jobs=args.cpu_count)
    outdir = os.path.join(args.figures_dir or 'figures', 'null_network')
    write_null_edge_report(rows, os.path.join(outdir, 'null_network_report.md'))
    with open(os.path.join(outdir, 'null_network_results.json'), 'w') as fh:
        json.dump(rows, fh, indent=1)
    return rows


def _graph_null_hour(network_table: pd.DataFrame, ts, window_bars: int, n_surrogates: int, edge_filter: str,
                     fdr_q: float, pvalue_method: str, n_shuffles: int, top_k, seed: int) -> dict:
    """The observed graph of one hour and `n_shuffles` graphs of the same window with EVERY series shuffled in time."""
    from NetworkAnalysisTools.Models import transfer_entropy_matrix
    pos = network_table.index.searchsorted(ts, side='left')
    window = network_table.iloc[max(0, pos - window_bars):pos]
    window = window.loc[:, window.notna().all(axis=0)]
    if window.shape[1] < 2 or len(window) <= 30:
        return None
    rng = np.random.default_rng(seed)
    kw = dict(n_surrogates=n_surrogates, edge_filter=edge_filter, fdr_q=fdr_q, pvalue_method=pvalue_method)

    def summary(te):
        te = np.array(te, dtype=float)
        np.fill_diagonal(te, 0.0)
        return int((te > 0).sum()), graph_entropy(te, top_k=top_k, normalise='size')

    observed = summary(transfer_entropy_matrix(window, seed=seed, **kw).to_numpy())
    null = []
    for b in range(n_shuffles):
        shuffled = pd.DataFrame({c: rng.permutation(window[c].to_numpy()) for c in window.columns}, index=window.index)
        null.append(summary(transfer_entropy_matrix(shuffled, seed=seed + 1 + b, **kw).to_numpy()))
    return {'n_nodes': int(window.shape[1]), 'observed': observed, 'null': null}


def run_graph_null(args, n_hours: int = 200, n_shuffles: int = 5, seed: int = 0) -> dict:
    """
    Graph-level calibration of the edge test (review point 7). For `n_hours` randomly drawn hours, the graph is
    rebuilt `n_shuffles` times on the same window with EVERY series shuffled in time, which destroys all lagged
    dependence: every edge of such a graph is spurious. Reports, under the current edge test (--te_surrogates,
    --te_edge_filter, --te_fdr_q): the share of null graphs with at least one edge (graph-level false-positive rate),
    their number of edges and entropy, and how the observed graphs compare (edges and entropy against the null).
    Writes <figures_dir>/graph_null/graph_null_report.md and .json.
    """
    common = build_inputs(args)
    network_table, window_bars = common['network_table'], common['window_bars']
    step = pd.to_timedelta(args.graph_freq or args.freq)
    stamps = network_table.index[network_table.index == network_table.index.floor(step)]
    stamps = stamps[network_table.index.get_indexer(stamps) >= window_bars]
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(stamps), size=min(n_hours, len(stamps)), replace=False))
    from joblib import Parallel, delayed
    print(f"[graph_null] {len(chosen)} hours x {n_shuffles} fully shuffled graphs, {args.te_surrogates} shuffles per edge, "
          f"edge test {args.te_edge_filter}")
    hours = Parallel(n_jobs=args.cpu_count)(
        delayed(_graph_null_hour)(network_table, stamps[i], window_bars, args.te_surrogates, args.te_edge_filter,
                                  args.te_fdr_q, args.te_pvalue_method, n_shuffles, args.entropy_top_k or None,
                                  seed + 1000 * j) for j, i in enumerate(chosen))
    hours = [h for h in hours if h]
    if not hours:
        raise RuntimeError("no hour had a complete estimation window")
    obs_edges = np.array([h['observed'][0] for h in hours], dtype=float)
    obs_H = np.array([h['observed'][1] for h in hours], dtype=float)
    null_edges = np.array([e for h in hours for e, _ in h['null']], dtype=float)
    null_H = np.array([v for h in hours for _, v in h['null']], dtype=float)
    q95_edges = float(np.quantile(null_edges, 0.95))
    defined = null_H[np.isfinite(null_H)]
    n_nodes = int(np.median([h['n_nodes'] for h in hours]))
    res = {'settings': {'n_hours': len(hours), 'n_shuffles': n_shuffles, 'te_surrogates': int(args.te_surrogates),
                        'te_edge_filter': args.te_edge_filter, 'te_fdr_q': float(args.te_fdr_q),
                        'te_pvalue_method': args.te_pvalue_method, 'n_nodes': n_nodes},
           'null': {'share_graphs_with_edge': float(np.mean(null_edges > 0)), 'mean_edges': float(null_edges.mean()),
                    'q95_edges': q95_edges, 'share_undefined_entropy': float(np.mean(~np.isfinite(null_H))),
                    'mean_entropy': float(defined.mean()) if len(defined) else None,
                    'q95_entropy': float(np.quantile(defined, 0.95)) if len(defined) else None},
           'observed': {'mean_edges': float(obs_edges.mean()), 'share_empty': float(np.mean(obs_edges == 0)),
                        'share_undefined_entropy': float(np.mean(~np.isfinite(obs_H))),
                        'mean_entropy': float(np.nanmean(obs_H)) if np.isfinite(obs_H).any() else None,
                        'share_edges_above_null_q95': float(np.mean(obs_edges > q95_edges))}}
    f = lambda x, s_='.3f': 'n/a' if x is None else format(x, s_)
    nl, ob = res['null'], res['observed']
    lines = ["# Edge test -- graph-level null on the real data", "",
             f"{len(hours)} randomly drawn hours; graphs of about {n_nodes} series ({n_nodes * (n_nodes - 1)} possible "
             f"edges) estimated on {window_bars} bars with {args.te_surrogates} shuffles per edge and the "
             f"{args.te_edge_filter} edge test" + (f" at {args.te_fdr_q:g}" if args.te_edge_filter != 'quantile' else '')
             + f". Each window is also rebuilt {n_shuffles} times with every series shuffled in time, which keeps each "
             "series' distribution but destroys all lagged dependence, so every edge of those graphs is spurious.", "",
             "| | graphs with any edge | edges per graph | 95% quantile of edges | entropy undefined | mean entropy |",
             "|---|---|---|---|---|---|",
             f"| fully shuffled (null) | {f(nl['share_graphs_with_edge'], '.1%')} | {f(nl['mean_edges'], '.2f')} | "
             f"{f(nl['q95_edges'], '.0f')} | {f(nl['share_undefined_entropy'], '.1%')} | {f(nl['mean_entropy'])} |",
             f"| observed | {f(1 - ob['share_empty'], '.1%')} | {f(ob['mean_edges'], '.2f')} | | "
             f"{f(ob['share_undefined_entropy'], '.1%')} | {f(ob['mean_entropy'])} |", "",
             f"Share of observed graphs with more edges than the 95% quantile of the null: "
             f"{f(ob['share_edges_above_null_q95'], '.1%')}.", "",
             "\"Graphs with any edge\" under the null is the graph-level false-positive rate of the edge test (its "
             "family-wise error rate when no flow is real). The entropy of a graph with no edge is undefined, so such "
             "hours are not tested; the share of observed graphs in that case is the share of hours the test cannot "
             "use under this edge test.", ""]
    outdir = os.path.join(args.figures_dir or 'figures', 'graph_null')
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'graph_null_report.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    with open(os.path.join(outdir, 'graph_null.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(f"[graph_null] saved {os.path.join(outdir, 'graph_null_report.md')}")
    export_latex(os.path.join(outdir, 'graph_null_report.md'))
    return res


def run_simulation(figures_dir: str, make_plots: bool = True, **design) -> dict:
    """
    Monte Carlo study of the PreCrash test on simulated data with a known structure, for networks of increasing
    size (NetworkAnalysisTools/SimulationStudy.py; needs no market data). Writes simulation_report.md,
    simulation_results.json and, unless make_plots=False, simulation_power.pdf to `figures_dir`.
    `design` is passed to run_simulation_study (n_nodes_grid, strengths, n_obs, n_surrogates, n_normal, ...).
    """
    results = run_simulation_study(**design)
    paths = {'results': save_simulation_results(results, os.path.join(figures_dir, 'simulation_results.json')),
             'report': write_simulation_report(results, os.path.join(figures_dir, 'simulation_report.md'))}
    if make_plots:
        try:
            plot_simulation(results, figures_dir)
            paths['figure'] = os.path.join(figures_dir, 'simulation_power.pdf')
        except Exception as exc:                      # a missing browser for the PDF export must not lose the run
            print(f"[run_simulation] WARNING: figure not written ({type(exc).__name__}: {str(exc)[:200]})")
    return {'results': results, 'paths': paths}


def build_parser() -> argparse.ArgumentParser:
    """
    The command line of main.py (also used by the tests to build the same settings). The DEFAULTS are the thesis
    configuration (walk-forward over 2023-2025, 1000 shuffles with a 5% false-discovery-rate edge test, option
    nodes), so a run without flags reproduces the reported numbers; every departure must be asked for explicitly.
    """
    parser = argparse.ArgumentParser(description='Script running all analyses presented in the paper')
    parser.add_argument('--target_path', type=str, help='Target directory to read data from.', default='./data_centre')
    parser.add_argument('--start_date', help='Start date', default='2023-01-01', type=str)
    parser.add_argument('--end_date', help='End date', default='2026-01-01', type=str)
    parser.add_argument('--freq', default='5m', type=str,
                        help='Bar size of the series the graphs are estimated on (polars notation: 5m, 1h). '
                             'Default 5m.')
    parser.add_argument('--cpu_count', type=int, default=2,
                        help='Number of parallel processes (GLASSO fits, transfer-entropy graphs, option chains).')
    parser.add_argument('--L', type=int, default=7,
                        help='Number of consecutive graphs in each input sequence (7 = the last 7 hours of hourly '
                             'graphs). It sets the estimation window (L days) only when --window_hours is 0.')
    parser.add_argument('--crash_share', type=float, default=.1,
                        help='Share of training-period bars in the crash state; sets the threshold of the '
                             'volatility-scaled drawdown that defines a crash (see add_drawdown_dummy).')
    parser.add_argument('--no_plots', action='store_true', help='Skip writing PDF figures.')
    parser.add_argument('--horizons_steps', type=int, nargs='+', default=[1, 6, 12, 24],
                        help='Forecast horizons, in graph steps (hours with --graph_freq 1h), at which power and the '
                             'incremental-value test are reported. Default 1 6 12 24.')
    parser.add_argument('--alpha_levels', type=float, nargs='+', default=[0.01, 0.05, 0.1],
                        help='Significance levels of the Crash test.')
    parser.add_argument('--val_frac', type=float, default=0.1,
                        help='Share of samples in the validation block (model selection and the start of the '
                             'benchmark). Default 0.1.')
    parser.add_argument('--figures_dir', type=str, default='./figures_pooled',
                        help='Where the reports, results and figures are written. Default ./figures_pooled.')
    parser.add_argument('--entropy_top_k', type=int, default=0,
                        help='Graph entropy uses each node\'s top-k outgoing edges (default 0 = every edge that '
                             'survives the noise floor).')
    parser.add_argument('--benchmark_window_days', type=float, default=30,
                        help='Rolling benchmark: H_bar^N and the critical value come from the normal windows of '
                             'the previous this-many days (0 = fixed benchmark from the validation block).')
    parser.add_argument('--no_glasso_cache', action='store_true',
                        help='Do not save / reuse the GLASSO fits (<figures_dir>/glasso_fits.pkl).')
    parser.add_argument('--graph_freq', type=str, default='1h',
                        help='Spacing of the graphs and of the crash labels. Default 1h; must not be finer than '
                             '--freq.')
    parser.add_argument('--window_hours', type=float, default=24,
                        help='Hours of data each graph is estimated on. Default 24; 0 = L days.')
    parser.add_argument('--te_surrogates', type=int, default=1000,
                        help='Noise floor for transfer entropy: number of time-shuffles of the source series each '
                             'edge is compared with (default 1000; 0 = off, every edge kept).')
    parser.add_argument('--te_edge_filter', type=str, default='fdr', choices=['quantile', 'fdr', 'bonferroni'],
                        help='How an edge survives the noise floor: fdr = Benjamini-Hochberg across the edges of each '
                             'graph at --te_fdr_q (default); quantile = above the 95%% quantile of its own shuffles '
                             '(every edge screened separately, the original rule); bonferroni = family-wise at '
                             '--te_fdr_q.')
    parser.add_argument('--te_fdr_q', type=float, default=0.05,
                        help='False-discovery rate (fdr) or family-wise level (bonferroni) of the edge test.')
    parser.add_argument('--te_lag', type=int, default=1,
                        help='Lag of the transfer entropy in bars (1 = 5 minutes at --freq 5m).')
    parser.add_argument('--te_surrogate_block', type=int, default=1,
                        help='Shuffle the source in blocks of this many bars (1 = observation by observation).')
    parser.add_argument('--tgnn_tune', action='store_true',
                        help='Choose the TGNN settings on the validation block of every fold among main.TGNN_GRID.')
    parser.add_argument('--tgnn_seeds', type=int, default=1,
                        help='Train the chosen TGNN with this many seeds and average the networks.')
    parser.add_argument('--te_pvalue_method', type=str, default='empirical', choices=['empirical', 'normal'],
                        help='Edge p-values from the shuffles: empirical (exact, but never below 1/(S+1), so fdr needs '
                             'a few hundred shuffles or more) or normal (tail of the standardised TE; too liberal, see --null_network).')
    parser.add_argument('--crash_index', type=str, default='equal', choices=['equal', 'btc', 'weighted'],
                        help='Market index of the crash definition: equal-weighted (default), Bitcoin only, or fixed '
                             'weights (--crash_index_weights).')
    parser.add_argument('--crash_index_weights', type=str, nargs='+', default=None,
                        help='Weights of the weighted crash index, e.g. BTC=0.62 ETH=0.22 SOL=0.08 BNB=0.08.')
    parser.add_argument('--crash_hold_hours', type=float, default=None,
                        help='Hours the crash state stays on after the last breach (default: a quarter of the '
                             'one-day drawdown window, i.e. 6).')
    parser.add_argument('--svix_underlyings', type=str, nargs='+', default=None,
                        help='With --use_options: restrict the SVIX nodes to these underlyings (e.g. BTC ETH). Default: '
                             'every asset with option chains. At each bar the crypto SVIX is the equally weighted '
                             'average over the underlyings available at that bar; the nodes appear once in the network.')
    parser.add_argument('--use_options', action=argparse.BooleanOptionalAction, default=True,
                        help='Add three option-implied nodes to the network: SVIX at 1 day, 1 week and 1 month from '
                             'the daily option chains (<asset>/<year>/options/<date>) of --svix_underlyings; computed '
                             'in parallel and cached in <figures_dir>/svix_cache. On by default (15 nodes); '
                             '--no-use_options gives the 12 market nodes only.')
    parser.add_argument('--walk_forward_folds', type=int, default=6,
                        help='Expanding-window evaluation: retrain the model this many times on a growing history, '
                             'each time testing on the next block, and pool the test blocks (writes '
                             'walk_forward_report.md). Default 6; 0 = single train / validation / test split.')
    parser.add_argument('--oos_frac', type=float, default=0.7,
                        help='Walk-forward only: share of the sample covered by the pooled test blocks. Default 0.7.')
    parser.add_argument('--onset_max_drawdown', type=float, default=None,
                        help='Calm onsets: a window counts towards power and the incremental-value test only if its '
                             'scaled drawdown is above -c * kappa (e.g. 0.5), so that onsets the current drawdown '
                             'predicts mechanically (market already near the threshold) are left out. Default: off.')
    parser.add_argument('--benchmark_exclusion_hours', type=float, default=0,
                        help='Normal hours within this many hours after a crash hour never enter the reference set of '
                             'the test (default 0 = none).')
    parser.add_argument('--skip_tgnn', action='store_true',
                        help='Train the TGNN for one epoch only and leave its crash probability out of the '
                             'incremental-value test (the statistic does not use it); for quick sensitivity runs.')
    parser.add_argument('--economic_value', type=str, default=None,
                        help='Path to a walk_forward_windows.parquet: rerun the economic evaluation of the alarms '
                             '(de-risking backtest, economic_value.md) next to it and exit.')
    parser.add_argument('--graph_null', action='store_true',
                        help='Graph-level null of the edge test: rebuild the graphs of randomly drawn hours with EVERY '
                             'series shuffled in time (no flow is real) and compare their edges and entropy with the '
                             'observed graphs; writes graph_null/graph_null_report.md. Uses --stability_hours.')
    parser.add_argument('--replot', type=str, default=None,
                        help='Path to a walk_forward_results.json: redraw the pooled figures next to it and exit '
                             '(nothing is recomputed).')
    parser.add_argument('--robustness', action='store_true',
                        help='Rerun the walk-forward evaluation with one design choice changed at a time (window, '
                             'noise floor, benchmark length, crash share) and write robustness/robustness_report.md.')
    parser.add_argument('--robustness_variants', type=str, nargs='+', default=None,
                        help='--robustness: run only the baseline and the variants whose name contains one of these '
                             'strings (case-insensitive), e.g. "crash index" "crash hold" "shuffles" "edge test". '
                             'Default: every variant.')
    parser.add_argument('--crash_sensitivity', action='store_true',
                        help='Rerun the walk-forward evaluation for every crash share in --crash_shares and write '
                             'crash_share_sensitivity/ (report, results and crash_share_sensitivity.pdf).')
    parser.add_argument('--crash_shares', type=float, nargs='+', default=list(CRASH_SHARE_GRID),
                        help='Crash shares of the sensitivity analysis (default 0.025 0.05 0.075 0.1 0.125 0.15 0.2).')
    parser.add_argument('--sensitivity_epochs', type=int, default=None,
                        help='TGNN training epochs in the sensitivity analysis (default: config.N_EPOCHS).')
    parser.add_argument('--loeo', type=str, default=None,
                        help='Path to a walk_forward_windows.parquet: recompute the pooled results with each crash '
                             'episode removed in turn (leave_one_episode_out.md next to it) and exit.')
    parser.add_argument('--surrogate_stability', action='store_true',
                        help='Rebuild the graphs of randomly drawn hours with 20, 100, 500 and 1000 shuffles under each '
                             'edge test and write surrogate_stability/surrogate_stability.md (to choose --te_surrogates).')
    parser.add_argument('--stability_hours', type=int, default=200, help='Hours drawn by --surrogate_stability.')
    parser.add_argument('--null_network', action='store_true',
                        help='Count the spurious edges each edge test keeps on independent series (graph-level '
                             'false-positive rate) and write null_network/null_network_report.md; needs no data.')
    parser.add_argument('--null_n_nodes', type=int, default=12, help='--null_network: number of series per graph.')
    parser.add_argument('--null_phis', type=float, nargs='+', default=[0.0, 0.5],
                        help='--null_network: AR(1) coefficients of the independent series.')
    parser.add_argument('--null_windows', type=int, default=200, help='--null_network: graphs per setting.')
    parser.add_argument('--replot_sensitivity', type=str, default=None,
                        help='Path to a crash_share_results.json: redraw crash_share_sensitivity.pdf next to it and exit.')
    parser.add_argument('--simulate', action='store_true',
                        help='Run the simulation study (size and power on simulated data, by network size) and '
                             'exit; needs no market data. Uses --freq, --window_hours, --te_surrogates, '
                             '--alpha_levels, --cpu_count and --figures_dir (default ./figures_simulation).')
    parser.add_argument('--sim_n_nodes', type=int, nargs='+', default=[5, 10, 15, 20, 30, 50, 100],
                        help='Simulation: network sizes N.')
    parser.add_argument('--sim_strengths', type=float, nargs='+', default=[0.05, 0.10, 0.15, 0.20],
                        help='Simulation: coefficient of the additional (diffuse) links in the stressed regime.')
    parser.add_argument('--sim_n_normal', type=int, default=400, help='Simulation: normal windows per N.')
    parser.add_argument('--sim_n_stressed', type=int, default=150,
                        help='Simulation: stressed windows per N and strength.')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    if args.simulate:
        bars = int(round((args.window_hours or 24) * pd.to_timedelta('1h') / pd.to_timedelta(args.freq)))
        run_simulation(figures_dir=args.figures_dir or './figures_simulation', make_plots=not args.no_plots,
                       n_nodes_grid=args.sim_n_nodes, strengths=args.sim_strengths, n_obs=bars,
                       n_surrogates=args.te_surrogates, n_normal=args.sim_n_normal, n_stressed=args.sim_n_stressed,
                       pool_size=min(200, args.sim_n_normal // 2),
                       alpha_levels=args.alpha_levels, n_jobs=args.cpu_count, edge_filter=args.te_edge_filter,
                       fdr_q=args.te_fdr_q, pvalue_method=args.te_pvalue_method)
        raise SystemExit(0)
    if args.null_network:
        run_null_network(args, n_windows=args.null_windows)
        raise SystemExit(0)
    if args.loeo:
        run_loeo(args.loeo, make_plots=not args.no_plots)
        raise SystemExit(0)
    if args.surrogate_stability:
        run_surrogate_stability(args, n_hours=args.stability_hours)
        raise SystemExit(0)
    if args.graph_null:
        run_graph_null(args, n_hours=args.stability_hours)
        raise SystemExit(0)
    if args.economic_value:
        run_economic_value(pd.read_parquet(args.economic_value),
                           outdir=os.path.dirname(os.path.abspath(args.economic_value)), make_plots=not args.no_plots)
        raise SystemExit(0)
    if args.replot:
        with open(args.replot) as fh:
            plot_walk_forward(json.load(fh), args.figures_dir or os.path.dirname(os.path.abspath(args.replot)))
        raise SystemExit(0)
    if args.replot_sensitivity:
        with open(args.replot_sensitivity) as fh:
            saved = json.load(fh)
        plot_crash_share_sensitivity(saved['rows'], os.path.dirname(os.path.abspath(args.replot_sensitivity)),
                                     baseline=saved.get('baseline', 0.1))
        raise SystemExit(0)
    if args.robustness:
        run_robustness(args)
        raise SystemExit(0)
    if args.crash_sensitivity:
        run_crash_share_sensitivity(args, shares=args.crash_shares, n_epochs=args.sensitivity_epochs,
                                    make_plots=not args.no_plots)
        raise SystemExit(0)
    details = {}
    common = build_inputs(args, details=details)
    if args.walk_forward_folds:
        pooled_plots = common.pop('make_plots')
        run_walk_forward(pooled_plots=pooled_plots, n_folds=args.walk_forward_folds, oos_frac=args.oos_frac,
                         **walk_forward_extras(args, details), **common)
    else:
        run_pipeline(test_frac=args.test_frac, **common)