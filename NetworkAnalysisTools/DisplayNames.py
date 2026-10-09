"""
DisplayNames.py

How the variables are written in what a reader sees. Inside the pipeline the statistic is always called 'T' and
the spectral radius 'rho' (dictionary keys, JSON files, column names); only figures and reports use the symbols.

    display('T + rho')               -> '&#x1D4AF; + &#961;'   (figures: plotly renders HTML entities)
    display('T + rho', html=False)   -> '𝒯 + ρ'                (Markdown reports: plain Unicode)
"""

T_HTML, RHO_HTML = '&#x1D4AF;', '&#961;'          # script T (U+1D4AF) and rho
T_TEXT, RHO_TEXT = '\U0001d4af', 'ρ'
_HTML = {'T': T_HTML, 'rho': RHO_HTML}
_TEXT = {'T': T_TEXT, 'rho': RHO_TEXT}


def display(name: str, html: bool = True) -> str:
    """Display form of a variable or model name built from 'T', 'rho' and other names joined by ' + '."""
    table = _HTML if html else _TEXT
    return ' + '.join(table.get(part, part) for part in str(name).split(' + '))


def display_increment(added: str, given: str, html: bool = True) -> str:
    """'T added to rho' -> '𝒯 added to ρ'."""
    return f'{display(added, html)} added to {display(given, html)}'
