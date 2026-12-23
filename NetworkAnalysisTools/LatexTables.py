"""
LatexTables.py

LaTeX versions of the Markdown reports: every pipe table of a report becomes a booktabs table (threeparttable, with
the section's text as notes), written next to the report as <report>.tex. Formatting rules:

    𝒯, ρ, α, κ, Δ               ->  $\\mathcal{T}$, $\\rho$, $\\alpha$, $\\kappa$, $\\Delta$
    "+0.027 (p=0.040)"           ->  $+0.027^{**}$          (one-sided p-value -> stars: * 10%, ** 5%, *** 1%)
    "+0.027 (0.040)"             ->  $+0.027^{**}$          (same, as in the walk-forward gains table)
    "0.300 [0.200, 0.400]"       ->  0.300 with the interval in small type underneath
    "-0.017"                     ->  $-0.017$               (a true minus sign)
    "n/a", "None", empty         ->  --
Tables with many columns and few rows are transposed; a table wider than the text is shrunk to the text width;
tables with more than 35 rows are set as longtables.

Preamble needed: \\usepackage{booktabs, threeparttable, makecell, longtable, adjustbox, amsmath, amssymb}
"""

import os
import re
from typing import List, Optional, Tuple

PREAMBLE = r"\usepackage{booktabs, threeparttable, makecell, longtable, adjustbox, amsmath, amssymb}"
_SYMBOLS = [('\U0001d4af', r'$\mathcal{T}$'), ('ρ', r'$\rho$'), ('α', r'$\alpha$'), ('κ', r'$\kappa$'),
            ('Δ', r'$\Delta$'), ('≤', r'$\leq$'), ('≥', r'$\geq$'), ('±', r'$\pm$'), ('×', r'$\times$'),
            ('–', '--'), ('—', '---')]
_SPECIAL = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{',
            '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
_NUMBER = r'[+-]?\d+(?:\.\d+)?%?'


def _short_times(text: str) -> str:
    """'2025-01-29 15:00:00+00:00' -> '2025-01-29 15:00' (and midnight -> the date alone)."""
    text = re.sub(r'(\d{4}-\d{2}-\d{2})[ T]00:00(?::00)?(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?', r'\1', text)
    return re.sub(r'(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})(?::\d{2})?(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?', r'\1 \2', text)


def escape(text: str) -> str:
    """Plain text -> LaTeX: special characters escaped, `code` in typewriter type, Greek and script letters as math."""
    out, parts = [], re.split(r'(`[^`]*`)', _short_times(str(text)))
    for part in parts:
        if part.startswith('`') and part.endswith('`') and len(part) > 1:
            body = ''.join(_SPECIAL.get(c, c) for c in part[1:-1])
            for symbol, latex in _SYMBOLS:
                body = body.replace(symbol, latex)
            out.append(r'\texttt{' + body + '}')
            continue
        body = ''.join(_SPECIAL.get(c, c) for c in part)
        body = body.replace('**', '')                          # Markdown bold markers
        for symbol, latex in _SYMBOLS:
            body = body.replace(symbol, latex)
        out.append(body)
    return ''.join(out).replace('$$', '')


def stars(p: Optional[float]) -> str:
    if p is None:
        return ''
    return '^{***}' if p < 0.01 else '^{**}' if p < 0.05 else '^{*}' if p < 0.10 else ''


def _number(value: str) -> str:
    value = value.replace('%', r'\%')
    return f'${value}$' if value.startswith(('-', '+')) else value


def format_cell(cell: str) -> Tuple[str, bool]:
    """(LaTeX cell, whether it uses significance stars)."""
    c = str(cell).strip()
    if c in ('', 'n/a', 'None', 'nan', 'NaN'):
        return '--', False
    # a value with a p-value in brackets: the value has decimals and the p-value lies in [0, 1]
    m = re.fullmatch(r'([+-]?\d+\.\d+%?) \((?:p=)?(0?\.\d+|0|1(?:\.0+)?|n/a)\)', c)
    if m:
        p = None if m.group(2) == 'n/a' else float(m.group(2))
        value = m.group(1).replace('%', r'\%')
        return f'${value}{stars(p)}$', True
    m = re.fullmatch(rf'({_NUMBER}) \[([^\]]*)\]', c)
    if m:
        return r'\makecell{' + _number(m.group(1)) + r' \\ {\footnotesize [' + escape(m.group(2)) + ']}}', False
    if re.fullmatch(_NUMBER, c):
        return _number(c), False
    return escape(c), False


def parse_markdown(text: str) -> Tuple[str, List[dict]]:
    """(report title, [{'section', 'header', 'rows', 'notes'}]) from a Markdown report."""
    title, section, tables, notes_since = '', '', [], []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith('# ') and not title:
            title = line[2:].strip()
        elif line.startswith('#'):
            section = line.lstrip('#').strip()
            notes_since = []
        elif line.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append(lines[i].rstrip())
                i += 1
            cells = lambda row: [c.strip() for c in row.strip().strip('|').split('|')]
            rows = [cells(r) for r in block if not re.fullmatch(r'\|?[\s\-:|]+\|?', r)]
            if rows:
                tables.append({'section': section, 'header': rows[0], 'rows': rows[1:], 'notes': list(notes_since)})
            notes_since = []
            # text after the table, up to the next heading or table, also describes it
            j = i
            while j < len(lines) and not lines[j].startswith(('#', '|')):
                if lines[j].strip():
                    tables[-1]['notes'].append(lines[j].strip()) if rows else None
                j += 1
            i = j
            continue
        elif line.strip():
            notes_since.append(line.strip())
        i += 1
    return title, tables


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')[:60]


def transpose(header: list, rows: list) -> Tuple[list, list]:
    """Columns become rows: the first header cell stays the corner, the first column becomes the new header."""
    n_cols = max([len(header)] + [len(r) for r in rows])
    header = header + [''] * (n_cols - len(header))
    rows = [r + [''] * (n_cols - len(r)) for r in rows]
    new_header = [header[0]] + [r[0] for r in rows]
    new_rows = [[header[j]] + [r[j] for r in rows] for j in range(1, n_cols)]
    return new_header, new_rows


def table_to_latex(table: dict, title: str, label: str) -> str:
    header, rows = table['header'], table['rows']
    n_cols = max([len(header)] + [len(r) for r in rows])
    if n_cols > 9 and len(rows) + 1 < n_cols:
        # many columns, few rows (e.g. models across, horizons down): one row per column reads better
        header, rows = transpose(header, rows)
        n_cols = max([len(header)] + [len(r) for r in rows])
    header = header + [''] * (n_cols - len(header))
    used_stars = False
    body = []
    for row in rows:
        row = row + [''] * (n_cols - len(row))
        cells = []
        for k, cell in enumerate(row):
            if k == 0:
                cells.append(escape(cell) if cell not in ('n/a', 'None') else '--')
            else:
                latex, starred = format_cell(cell)
                used_stars |= starred
                cells.append(latex)
        body.append(' & '.join(cells) + r' \\')
    head = ' & '.join(r'\makecell{' + escape(h).replace(' (', r' \\ (') + '}' if len(h) > 18 else escape(h)
                      for h in header) + r' \\'
    spec = 'l' + 'c' * (n_cols - 1)
    caption = escape(f"{title}: {table['section']}" if table['section'] else title)
    notes = [escape(n.lstrip('- ')) for n in table['notes'] if not n.startswith('|')]
    if used_stars:
        notes.append(r'$^{*}$, $^{**}$, $^{***}$: one-sided $p < 0.10$, $0.05$, $0.01$ (paired block bootstrap).')
    note_text = ' '.join(notes)
    if len(rows) > 35:                                         # long table: may run over several pages
        return '\n'.join([
            r'{\small', r'\begin{longtable}{' + spec + '}',
            r'\caption{' + caption + (r' \\ \footnotesize ' + note_text if note_text else '') + r'}\label{tab:' + label
            + r'} \\', r'\toprule', head, r'\midrule', r'\endfirsthead',
            r'\toprule', head, r'\midrule', r'\endhead', r'\bottomrule', r'\endlastfoot',
            *body, r'\end{longtable}', '}', ''])
    tabular = '\n'.join([r'\begin{tabular}{@{}' + spec + '@{}}', r'\toprule', head, r'\midrule', *body,
                         r'\bottomrule', r'\end{tabular}'])
    return wide_table(tabular, caption, 'tab:' + label, note_text)


def wide_table(tabular: str, caption: str, label: str, note_text: str) -> str:
    """Caption and notes at the full text width; the tabular is shrunk only if it is wider than the text."""
    return '\n'.join([
        r'\begin{table}[htbp]', r'\centering', r'\small', r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\begin{adjustbox}{max width=\textwidth}', tabular, r'\end{adjustbox}',
        *([r'\par\vspace{4pt}', r'\begin{minipage}{\textwidth}', r'\footnotesize \textit{Notes:} ' + note_text,
           r'\end{minipage}'] if note_text else []),
        r'\end{table}', ''])


def markdown_to_latex(text: str, label_prefix: str = 'report') -> str:
    """Every table of a Markdown report as a LaTeX table, in order, with the packages it needs in a comment."""
    title, tables = parse_markdown(text)
    out = [f'% LaTeX tables generated from the Markdown report "{title}".',
           f'% Preamble: {PREAMBLE}', '']
    seen = {}
    for table in tables:
        label = f"{label_prefix}:{_slug(table['section'] or title)}"
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label += f"_{seen[label]}"
        out.append(table_to_latex(table, title, label))
    return '\n'.join(out)


def export_latex(md_path: str, tex_path: Optional[str] = None, verbose: bool = True) -> Optional[str]:
    """Writes <report>.tex next to a Markdown report. Never raises: a failure only skips the LaTeX version."""
    try:
        tex_path = tex_path or os.path.splitext(md_path)[0] + '.tex'
        with open(md_path) as fh:
            text = fh.read()
        prefix = _slug(os.path.splitext(os.path.basename(md_path))[0]) or 'report'
        with open(tex_path, 'w') as fh:
            fh.write(markdown_to_latex(text, prefix))
        if verbose:
            print(f"[export_latex] saved {tex_path}")
        return tex_path
    except Exception as exc:                                  # the Markdown report is what matters
        print(f"[export_latex] WARNING: no LaTeX version of {md_path} ({type(exc).__name__}: {exc})")
        return None


def standalone(tex_body_path: str, out_path: str) -> str:
    """A compilable document that \\input{}s a generated table file (to check or preview it)."""
    with open(out_path, 'w') as fh:
        fh.write('\n'.join([r'\documentclass[11pt]{article}', r'\usepackage[margin=2cm]{geometry}', PREAMBLE,
                            r'\begin{document}', r'\input{' + os.path.basename(tex_body_path).replace('.tex', '') + '}',
                            r'\end{document}', '']))
    return out_path


# ======================================================================================================================
# Hand-designed table: sensitivity to the crash share (shares as columns, panels as rows)
# ======================================================================================================================

def sensitivity_to_latex(rows: list, label: str = 'tab:crash_share_sensitivity') -> str:
    """The crash-share sensitivity rows (main.sensitivity_row) as one table with the crash shares as columns."""
    rows = sorted(rows, key=lambda r: r['crash_share'])
    n = len(rows)
    num = lambda x, s='.3f': '--' if x is None else (f'${format(x, s)}$' if format(x, s).startswith('-') else format(x, s))
    ci = lambda c: '' if not c or c[0] is None else r'{\footnotesize [' + f'{c[0]:.3f}, {c[1]:.3f}' + ']}'
    gain = lambda d: '--' if not d or d.get('delta_auc') is None else f"${d['delta_auc']:+.3f}{stars(d.get('p'))}$"
    line = lambda label_, values, indent=True: ('      & ' if indent else '') + label_ + ' & ' + ' & '.join(values) + r' \\'
    full = lambda label_, values: r'\multicolumn{2}{@{}l}{' + label_ + '} & ' + ' & '.join(values) + r' \\'
    dur = lambda r: ' / '.join('--' if r.get(k) is None else f"{r[k]:.0f}" for k in
                               ('duration_median', 'duration_mean', 'duration_max'))
    out = [r'\begin{table}[htbp]', r'\centering', r'\small', r'\begin{threeparttable}',
           r'\caption{Sensitivity of the results to the crash share}', r'\label{' + label + '}']
    tab = [r'\begin{tabular}{@{}l l ' + 'c' * n + '@{}}', r'\toprule',
           r' & & \multicolumn{' + str(n) + r'}{c}{Crash share} \\', r'\cmidrule(l){3-' + str(n + 2) + '}',
           ' & & ' + ' & '.join(f"{100 * r['crash_share']:g}\\%" for r in rows) + r' \\', r'\midrule',
           r'\multicolumn{' + str(n + 2) + r'}{@{}l}{\textit{Panel A: Crash definition}} \\', r'\addlinespace[2pt]',
           full(r'Threshold $\kappa$', [num(r.get('kappa'), '.2f') for r in rows]),
           full(r'Implied 24h drawdown (median, \%)', [num(r.get('implied_drawdown_pct'), '.2f') for r in rows]),
           full('Crash episodes (whole sample)', [str(r.get('n_episodes', '--')) for r in rows]),
           full('Episode duration (h): median / mean / max', [dur(r) for r in rows]),
           r'\addlinespace[4pt]',
           r'\multicolumn{' + str(n + 2) + r'}{@{}l}{\textit{Panel B: Empirical size at the 5\% level}} \\',
           r'\addlinespace[2pt]',
           full('Size', [num(r.get('size_5')) for r in rows]),
           full('', [ci(r.get('size_5_ci')) for r in rows]),
           full('Test windows', [str(r.get('n_windows', '--')) for r in rows]),
           r'\addlinespace[4pt]',
           r'\multicolumn{' + str(n + 2) + r'}{@{}l}{\textit{Panel C: Out-of-sample performance}} \\']
    for k in rows[0]['by_horizon']:
        h = [r['by_horizon'].get(k, {}) for r in rows]
        g = lambda key: [gain((x.get('gains') or {}).get(key)) for x in h]
        tab += [r'\addlinespace[2pt]',
                f'$t+{k}$ & Out-of-sample episodes & ' + ' & '.join(str(x.get('oos_episodes') or '--') for x in h) + r' \\',
                line(r'Power at the 10\% level', [num(x.get('power_10')) for x in h]),
                line('', [ci(x.get('power_10_ci')) for x in h]),
                line('False-alarm rate', [num(x.get('fpr_10')) for x in h]),
                line(r'AUC of $\mathcal{T}$', [num(x.get('auc_T')) for x in h]),
                line('AUC of drawdown', [num((x.get('auc') or {}).get('drawdown')) for x in h]),
                line(r'AUC of $\rho$', [num((x.get('auc') or {}).get('rho')) for x in h]),
                line('AUC of TGNN', [num((x.get('auc') or {}).get('TGNN')) for x in h]),
                line(r'$\Delta$AUC, $\mathcal{T}$ added to drawdown', g('T | drawdown')),
                line(r'$\Delta$AUC, $\mathcal{T}$ added to $\rho$', g('T | rho')),
                line(r'$\Delta$AUC, $\mathcal{T}$ added to TGNN', g('T | TGNN')),
                line(r'$\Delta$AUC, $\rho$ added to $\mathcal{T}$', g('rho | T')),
                line(r'$\Delta$AUC, TGNN added to $\mathcal{T}$', g('TGNN | T'))]
    tab += [r'\bottomrule', r'\end{tabular}']
    tabular = '\n'.join(tab)
    notes = SENSITIVITY_NOTES
    if n > 4:                                  # many shares: scale the table to the text width
        return '\n'.join([f'% Preamble: {PREAMBLE}', '',
                          wide_table(tabular, 'Sensitivity of the results to the crash share', label, notes)])
    out += [tabular, r'\begin{tablenotes}[flushleft]', r'\footnotesize', r'\item \textit{Notes:} ' + notes,
            r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}', '']
    return '\n'.join([f'% Preamble: {PREAMBLE}', ''] + out)


SENSITIVITY_NOTES = (
    r'Each column repeats the full walk-forward evaluation with a different crash share; '
    r'nothing else changes. The crash share sets the threshold $\kappa$ of the volatility-scaled drawdown: '
    r'$\kappa$ is calibrated so that this share of the calibration period is in the crash state, then held '
    r'fixed. A smaller share means rarer and more severe crashes; it also changes which windows are normal, and '
    r'therefore the reference set and critical values of the test. Brackets: 95\% moving-block bootstrap '
    r'interval (size) and 95\% episode-bootstrap interval (power). $\Delta$AUC is the out-of-sample gain in AUC '
    r'from adding the first variable to a logistic model containing the second; $^{*}$, $^{**}$, $^{***}$: '
    r'one-sided paired block-bootstrap $p<0.10$, $0.05$, $0.01$, not adjusted for the number of shares. --: not '
    r'available (too few crash onsets in a fitting or scoring block). The crash share was not chosen on these '
            r'results.')


SIZE_TABLE_CAPTION = 'Empirical size and false alarms of the test on the pooled out-of-sample normal-regime dates.'


def _level_entry(entries, alpha: float):
    """The entry of `entries` (dict keyed by level, or list of dicts with 'alpha') at level `alpha`."""
    if isinstance(entries, dict):
        for key, value in entries.items():
            if abs(float(key) - alpha) < 1e-9:
                return value
        return None
    return next((e for e in entries or [] if abs(float(e.get('alpha', -1)) - alpha) < 1e-9), None)


def size_table_to_latex(size: dict, calibration: Optional[dict] = None, false_alarms: Optional[dict] = None,
                        steps_per_day: float = 24.0, block_len: Optional[int] = None, n_boot: Optional[int] = None,
                        label: str = 'tab:size', caption: str = SIZE_TABLE_CAPTION,
                        decision_rule_ref: str = r'Equation~\eqref{eqn:decision_rule}') -> str:
    """
    The size table of the manuscript: for each level alpha of `size` (StatisticalValidation.assess_size), the
    rejection rate under the critical-value rule (T_t > F^{-1}(1 - alpha)) and under its p-value form (p_t <= alpha,
    from `calibration`, StatisticalValidation.calibration_curve), each with its 95% moving-block-bootstrap interval
    in small type UNDER the rate, then how false alarms arrive (`false_alarms`, StatisticalValidation.false_alarm_runs:
    runs per week and mean run length, converted from windows to hours with `steps_per_day`). The caption is below
    the table, followed by the notes. Missing entries are shown as --.
    Preamble: booktabs, makecell, adjustbox, amsmath.
    """
    num = lambda x, s='.3f': '--' if x is None or x != x else format(x, s)
    cell = lambda rate, ci: '--' if rate is None or rate != rate else (
        r'\makecell{' + num(rate) + r' \\ {\footnotesize [' + f'{ci[0]:.3f}, {ci[1]:.3f}' + ']}}' if ci else num(rate))
    hours_per_window = 24.0 / steps_per_day if steps_per_day else float('nan')
    rows = []
    for alpha in sorted(float(a) for a in size):
        s = _level_entry(size, alpha) or {}
        c = _level_entry((calibration or {}).get('grid'), alpha) or {}
        f = _level_entry(false_alarms or {}, alpha) or {}
        mean_run = f.get('mean_run')
        rates = ' & '.join([cell(s.get('size'), s.get('size_ci')), cell(c.get('size'), c.get('ci'))])
        runs = ' & '.join([num(f.get('runs_per_week'), '.2f'),
                           num(None if mean_run is None else mean_run * hours_per_window, '.1f')])
        rows.append(f'{alpha:.2f} & {rates} & & {runs}' + r' \\')
    boot = 'moving-block-bootstrap intervals' + (
        '' if block_len is None and n_boot is None else ' (' + ', '.join(
            ([f'blocks of {_spell(block_len)} dates'] if block_len else []) +
            ([f'{n_boot:,} replications'.replace(',', '{,}')] if n_boot else [])) + ')')
    notes = (f'Rejection rates under the critical-value rule of {decision_rule_ref} and under its $p$-value form, '
             f'with 95\\% {boot} in brackets. A false-alarm run is a stretch of consecutive rejected normal-regime '
             'dates; runs arise because consecutive graphs are estimated on overlapping windows.')
    out = [r'\begin{table}[H]', r'\centering', r'\small', r'\begin{adjustbox}{max width=\textwidth}',
           r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
           r' & \multicolumn{2}{c}{Rejection rate} & & \multicolumn{2}{c}{False-alarm runs} \\',
           r'\cmidrule(lr){2-3}\cmidrule(lr){5-6}',
           r'$\alpha$ & $\mathcal{T}_t>F_{0,t}^{-1}(1-\alpha)$ & $p_t\leq\alpha$ & & Runs per week & '
           r'Mean length (h) \\', r'\midrule'] + rows + [
           r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\caption{' + caption + '}',
           r'\label{' + label + '}', r'\par\vspace{4pt}', r'\begin{minipage}{\textwidth}',
           r'\footnotesize \textit{Notes:} ' + notes, r'\end{minipage}', r'\end{table}', '']
    return '\n'.join(out)


def _spell(n) -> str:
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine',
             10: 'ten'}
    return words.get(int(n), str(int(n)))
