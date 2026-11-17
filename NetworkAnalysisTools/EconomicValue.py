"""
EconomicValue.py

Does the early-warning signal have economic value? (review point 11)

The alarms of the Crash test, and of its competitors, are turned into one simple de-risking rule and evaluated on
the pooled out-of-sample hours of the walk-forward run (walk_forward_windows.parquet):

    exposure_t = w_low  if the signal raised an alarm at t or in the previous (hold - 1) hours, else 1
    return_t   = exposure_t * R_{t -> t+1}  -  cost * |exposure_t - exposure_{t-1}|

R_{t -> t+1} is the simple return of the equally weighted index over the hour that FOLLOWS the decision time t
(column ret_next, a log return); every signal at t uses data strictly before t. Everything is fixed in advance and
the same for every signal -- the level (5%), the hold (6 hours, the hold of the crash state), the reduced exposure
(0 and 0.5) and the cost (10 basis points per unit of exposure traded) -- so nothing is tuned on these results.

Signals
    Crash test     the test itself: alarm when T_t exceeds its critical value at the 5% level
    T (quantile)   T above the 95% quantile of its own previous 30 days (720 hours)
    rho            correlation spectral radius above the 95% quantile of its previous 30 days
    drawdown       minus the scaled drawdown above the 95% quantile of its previous 30 days
    volatility     realised volatility above the 95% quantile of its previous 30 days
The 30-day quantile rule gives every continuous signal the same alarm rate (about 5%), so the comparison is about
WHEN each signal alarms, not how often. Two benchmarks need no signal: buy and hold, and volatility targeting
(exposure min(1, median volatility of the previous 30 days / current volatility)).

Reported per strategy: annualised return, volatility and Sharpe ratio, maximum drawdown, expected shortfall of
the hourly returns at 5%, the share of hours de-risked, the number of alarm episodes and the turnover. Differences
with buy and hold and with the drawdown rule carry 95% moving-block-bootstrap intervals (blocks of one week), since
hourly returns are dependent.
"""

import json
import os
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

ALPHA = 0.05
HOLD_HOURS = 6
LOW_EXPOSURES = (0.0, 0.5)
COST_BPS = 10.0
LOOKBACK_HOURS = 720
COLOURS = {'buy and hold': '#0b0b0b', 'volatility targeting': '#9467bd', 'Crash test': '#2a78d6',
           'T (quantile)': '#5e9fe0', 'rho': '#eb6834', 'drawdown': '#6b6b6b', 'volatility': '#b8860b'}


def rolling_quantile_alarm(signal: pd.Series, q: float = 1 - ALPHA, lookback: int = LOOKBACK_HOURS,
                           min_periods: int = 168) -> pd.Series:
    """Alarm when the signal exceeds the q-quantile of its own previous `lookback` values (strictly before t)."""
    threshold = signal.rolling(lookback, min_periods=min_periods).quantile(q).shift(1)
    return (signal > threshold) & threshold.notna() & signal.notna()


def signals_from_windows(windows: pd.DataFrame, alpha: float = ALPHA, lookback: int = LOOKBACK_HOURS) -> Dict[str, pd.Series]:
    """The alarm series (boolean, in window order) of every signal available in the windows frame."""
    w = windows
    out = {}
    crit = f'crit_{alpha:g}'
    if crit in w:
        out['Crash test'] = pd.Series(np.isfinite(w['T']) & np.isfinite(w[crit]) & (w['T'] > w[crit]), index=w.index)
    elif 'p_value' in w:
        out['Crash test'] = pd.Series(w['p_value'] <= alpha, index=w.index)
    continuous = {'T (quantile)': w['T'] if 'T' in w else None,
                  'rho': w['rho'] if 'rho' in w else None,
                  'drawdown': -w['scaled_drawdown'] if 'scaled_drawdown' in w else None,
                  'volatility': w['realised_volatility'] if 'realised_volatility' in w else None}
    for name, series in continuous.items():
        if series is not None and series.notna().sum() > lookback // 4:
            out[name] = rolling_quantile_alarm(series.astype(float), 1 - alpha, lookback)
    return out


def exposure_from_alarms(alarm: pd.Series, hold: int = HOLD_HOURS, low: float = 0.0) -> pd.Series:
    """Exposure `low` while an alarm raised in the last `hold` hours (including this one) is active, else 1."""
    active = alarm.astype(float).rolling(hold, min_periods=1).max() > 0
    return pd.Series(np.where(active, low, 1.0), index=alarm.index)


def strategy_returns(exposure: pd.Series, simple_returns: pd.Series, cost_bps: float = COST_BPS) -> pd.Series:
    """Hourly simple returns of a strategy holding `exposure` of the index, net of costs on the exposure traded."""
    trade = exposure.diff().abs().fillna(0.0)
    return exposure * simple_returns - cost_bps / 1e4 * trade


def performance(returns: pd.Series, exposure: Optional[pd.Series] = None, alarm: Optional[pd.Series] = None,
                periods_per_year: float = 24 * 365) -> dict:
    """Annualised return / volatility / Sharpe ratio, maximum drawdown, 5% expected shortfall and activity."""
    r = returns.dropna().to_numpy(dtype=float)
    if len(r) < 2:
        return {}
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    sd = r.std(ddof=1)
    tail = np.sort(r)[:max(1, int(np.ceil(0.05 * len(r))))]
    out = {'hours': int(len(r)), 'ann_return': float(r.mean() * periods_per_year),
           'ann_volatility': float(sd * np.sqrt(periods_per_year)),
           'sharpe': float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else float('nan'),
           'max_drawdown': float((wealth / peak - 1).min()), 'expected_shortfall_5': float(tail.mean()),
           'final_wealth': float(wealth[-1])}
    if exposure is not None:
        e = exposure.loc[returns.dropna().index]
        out['share_derisked'] = float((e < 1).mean())
        out['turnover_per_year'] = float(e.diff().abs().fillna(0).sum() / len(e) * periods_per_year)
    if alarm is not None:
        a = alarm.loc[returns.dropna().index].astype(bool).to_numpy()
        out['alarm_episodes'] = int(np.sum(a[1:] & ~a[:-1]) + int(a[0])) if len(a) else 0
    return out


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    block = int(np.clip(block, 1, n))
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def bootstrap_differences(returns_a: pd.Series, returns_b: pd.Series, block: int = 168, n_boot: int = 500,
                          seed: int = 0, periods_per_year: float = 24 * 365) -> dict:
    """
    a minus b on the same hours: Sharpe ratio, annualised return, expected shortfall (5%) and maximum drawdown, with
    95% moving-block-bootstrap intervals (both strategies resampled on the same blocks of hours).
    """
    both = pd.concat([returns_a, returns_b], axis=1).dropna()
    a, b = both.iloc[:, 0].to_numpy(dtype=float), both.iloc[:, 1].to_numpy(dtype=float)

    def stats(x):
        sd = x.std(ddof=1)
        wealth = np.cumprod(1 + x)
        peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
        tail = np.sort(x)[:max(1, int(np.ceil(0.05 * len(x))))]
        return np.array([x.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan,
                         x.mean() * periods_per_year, tail.mean(), (wealth / peak - 1).min()])

    point = stats(a) - stats(b)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = _block_indices(len(a), block, rng)
        draws.append(stats(a[idx]) - stats(b[idx]))
    draws = np.asarray(draws)
    lo, hi = np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)
    names = ('sharpe', 'ann_return', 'expected_shortfall_5', 'max_drawdown')
    return {name: {'diff': float(point[i]), 'ci': [float(lo[i]), float(hi[i])]} for i, name in enumerate(names)}


def run_economic_value(windows: pd.DataFrame, outdir: str, steps_per_day: float = 24.0, alpha: float = ALPHA,
                       hold: int = HOLD_HOURS, low_exposures: Sequence[float] = LOW_EXPOSURES,
                       cost_bps: float = COST_BPS, n_boot: int = 500, make_plots: bool = True, seed: int = 0) -> dict:
    """
    The de-risking evaluation of the module docstring on a walk_forward_windows frame (needs ret_next). Writes
    economic_value.md (+ .tex), economic_value.json and economic_value.pdf to `outdir`; returns the results.
    """
    if 'ret_next' not in windows:
        raise ValueError("the windows frame has no ret_next column (index return of the following hour)")
    w = windows.sort_values('timestamp').reset_index(drop=True)
    simple = np.expm1(w['ret_next'].astype(float))
    ppy = steps_per_day * 365
    lookback = int(round(30 * steps_per_day))
    hold = max(1, int(round(hold * steps_per_day / 24)))
    alarms = signals_from_windows(w, alpha=alpha, lookback=lookback)
    strategies, results = {}, {'settings': {'alpha': alpha, 'hold_steps': hold, 'low_exposures': list(low_exposures),
                                            'cost_bps': cost_bps, 'lookback_steps': lookback, 'n_boot': n_boot,
                                            'hours': int(simple.notna().sum()),
                                            'start': str(w['timestamp'].iloc[0]), 'end': str(w['timestamp'].iloc[-1])},
                               'strategies': {}, 'differences': {}}
    hold_all = pd.Series(1.0, index=w.index)
    strategies['buy and hold'] = (strategy_returns(hold_all, simple, cost_bps), hold_all, None)
    if 'realised_volatility' in w and w['realised_volatility'].notna().any():
        vol = w['realised_volatility'].astype(float)
        target = vol.rolling(lookback, min_periods=lookback // 4).median().shift(1)
        expo = (target / vol).clip(upper=1.0).where(target.notna() & (vol > 0), 1.0).fillna(1.0)
        strategies['volatility targeting'] = (strategy_returns(expo, simple, cost_bps), expo, None)
    for low in low_exposures:
        for name, alarm in alarms.items():
            expo = exposure_from_alarms(alarm, hold, low)
            strategies[f'{name} (exposure {low:g})'] = (strategy_returns(expo, simple, cost_bps), expo, alarm)
    for name, (ret, expo, alarm) in strategies.items():
        results['strategies'][name] = performance(ret, expo, alarm, ppy)
    base = strategies['buy and hold'][0]
    for name, (ret, _, _) in strategies.items():
        if name == 'buy and hold':
            continue
        entry = {'vs buy and hold': bootstrap_differences(ret, base, block=int(7 * steps_per_day), n_boot=n_boot,
                                                          seed=seed, periods_per_year=ppy)}
        low = name.rsplit('(exposure ', 1)[-1].rstrip(')') if '(exposure ' in name else None
        dd_name = f'drawdown (exposure {low})' if low else None
        if dd_name and dd_name in strategies and dd_name != name:
            entry['vs drawdown rule'] = bootstrap_differences(ret, strategies[dd_name][0], block=int(7 * steps_per_day),
                                                              n_boot=n_boot, seed=seed, periods_per_year=ppy)
        results['differences'][name] = entry
    os.makedirs(outdir, exist_ok=True)
    md_path = write_economic_report(results, os.path.join(outdir, 'economic_value.md'))
    with open(os.path.join(outdir, 'economic_value.json'), 'w') as fh:
        json.dump(results, fh, indent=1)
    results['report_path'] = md_path
    if make_plots:
        try:
            results['figure_path'] = plot_economic_value(strategies, w['timestamp'], outdir)
        except Exception as exc:                  # a missing browser for the PDF export must not lose the run
            print(f"[economic_value] WARNING: figure NOT written ({type(exc).__name__}: {str(exc)[:200]})")
    return results


def write_economic_report(results: dict, path: str) -> str:
    from NetworkAnalysisTools.LatexTables import export_latex
    st = results['settings']
    f = lambda x, s='.3f': 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, s)
    pct = lambda x: 'n/a' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'
    lines = ["# Crash test -- economic value of the alarms", "",
             f"Pooled out-of-sample hours {st['start'][:10]} to {st['end'][:10]} ({st['hours']} hours). Each signal "
             f"de-risks the equally weighted index to a lower exposure for {st['hold_steps']} hours after an alarm; "
             f"costs of {st['cost_bps']:g} basis points per unit of exposure traded. Alarms: the Crash test at the "
             f"{st['alpha']:g} level, and for the other signals a value above the {1 - st['alpha']:.0%} quantile of the "
             f"signal's previous {st['lookback_steps']} hours. All settings were fixed before the results were seen.", "",
             "| strategy | annual return | annual volatility | Sharpe ratio | maximum drawdown | expected shortfall 5% "
             "(hourly) | hours de-risked | alarm episodes | turnover per year |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in results['strategies'].items():
        lines.append(f"| {name} | {pct(r.get('ann_return'))} | {pct(r.get('ann_volatility'))} | {f(r.get('sharpe'), '.2f')} | "
                     f"{pct(r.get('max_drawdown'))} | {f(100 * r['expected_shortfall_5'], '.3f') + '%' if 'expected_shortfall_5' in r else 'n/a'} | "
                     f"{pct(r.get('share_derisked'))} | {r.get('alarm_episodes', '')} | {f(r.get('turnover_per_year'), '.1f')} |")
    cell = lambda d, key, scale=1.0, s='+.3f': 'n/a' if not d or key not in d else \
        f"{format(scale * d[key]['diff'], s)} [{format(scale * d[key]['ci'][0], s)}, {format(scale * d[key]['ci'][1], s)}]"
    for against in ('vs buy and hold', 'vs drawdown rule'):
        rows = [(name, e[against]) for name, e in results['differences'].items() if against in e]
        if not rows:
            continue
        lines += ["", f"## Differences {against.replace('vs', 'against')}", "",
                  "Strategy minus " + ("buy and hold" if against == 'vs buy and hold' else
                                       "the drawdown rule with the same exposure") +
                  "; 95% moving-block-bootstrap interval (blocks of one week) in brackets. Positive Sharpe, return, "
                  "expected shortfall and maximum drawdown differences are improvements (the last two are negative "
                  "numbers, so a positive difference means a smaller loss).", "",
                  "| strategy | Sharpe ratio | annual return (pp) | expected shortfall 5% (pp, hourly) | maximum drawdown (pp) |",
                  "|---|---|---|---|---|"]
        for name, d in rows:
            lines.append(f"| {name} | {cell(d, 'sharpe', 1, '+.2f')} | {cell(d, 'ann_return', 100, '+.1f')} | "
                         f"{cell(d, 'expected_shortfall_5', 100, '+.3f')} | {cell(d, 'max_drawdown', 100, '+.1f')} |")
    lines += ["", "The rule is deliberately simple and identical for every signal; it measures whether the timing of "
              "each signal's alarms protects against losses, not the best achievable strategy.", ""]
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines))
    print(f"[economic_value] saved {path}")
    export_latex(path)
    return path


def plot_economic_value(strategies: dict, timestamps, outdir: str, low: float = 0.0) -> str:
    """Wealth and drawdown of buy and hold, volatility targeting and every signal at exposure `low`."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    stamps = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=['Wealth (start = 1)', 'Drawdown from the running peak'])
    for name, (ret, _, _) in strategies.items():
        base = name.split(' (exposure ')[0]
        if '(exposure ' in name and not name.endswith(f'(exposure {low:g})'):
            continue
        r = ret.fillna(0.0).to_numpy(dtype=float)
        wealth = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
        colour = COLOURS.get(base, '#7f7f7f')
        width = 2.6 if base in ('Crash test', 'buy and hold') else 1.6
        fig.add_trace(go.Scatter(x=stamps, y=wealth, mode='lines', name=base, legendgroup=base,
                                 line=dict(color=colour, width=width)), row=1, col=1)
        fig.add_trace(go.Scatter(x=stamps, y=wealth / peak - 1, mode='lines', showlegend=False, legendgroup=base,
                                 line=dict(color=colour, width=width)), row=2, col=1)
    fig.update_yaxes(title_text='wealth', row=1, col=1)
    fig.update_yaxes(title_text='drawdown', tickformat='.0%', row=2, col=1)
    fig.update_xaxes(showline=True, linecolor='#52514e', showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='#e6e5e0', zeroline=False)
    fig.update_layout(title=f'De-Risking on the Alarms of Each Signal (Exposure {low:g} After an Alarm)'
                            '<br><sup>Pooled out-of-sample hours, net of costs; same rule for every signal</sup>',
                      width=1100, height=760, paper_bgcolor='white', plot_bgcolor='white',
                      legend=dict(orientation='h', yanchor='top', y=-0.08, x=0))
    path = os.path.join(outdir, 'economic_value.pdf')
    fig.write_image(path)
    print(f"[economic_value] saved {path}")
    return path
