import argparse
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
import re
from typing import Optional, Tuple, Union
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import polars as pl
import torch
from config import DATE_FORMAT, FEATURE_NAME_MAPPING, HEIGHT, LABEL_AXIS_FONT_SIZE, SYMBOLS, TITLE_FONT_SIZE, WIDTH
from data_centre.DataProcessing import DataReader, _kept_assets, add_drawdown_dummy, MARKET_NODE, svix_series, \
    _standardise_timestamp
MARKET_LABEL = "Crypto options"
from NetworkAnalysisTools.Models import transfer_entropy_matrix
MARKETS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
NODE_SIZE = 18            # marker diameter of the network nodes (px)
NODE_LABEL_SIZE = 15      # font size of the node labels (px)


# summary statistics of the EDA table, in column order (quantiles with linear interpolation, as numpy/pandas)
EDA_STATS = ["Total", "Mean", "Min", "P25", "P50", "P75", "Max"]
EDA_STAT_HEADERS = {"Total": "Total", "Mean": "Mean", "Min": "Min", "P25": r"25\% Perct.", "P50": r"50\% Perct.",
                    "P75": r"75\% Perct.", "Max": "Max"}


def _stat_expressions(column: str, total: pl.Expr) -> list:
    """Polars aggregations for EDA_STATS on `column`; `total` gives the Total column."""
    value = pl.col(column)
    return [total.alias("Total"), value.mean().alias("Mean"), value.min().alias("Min"),
            value.quantile(0.25, interpolation="linear").alias("P25"),
            value.quantile(0.50, interpolation="linear").alias("P50"),
            value.quantile(0.75, interpolation="linear").alias("P75"), value.max().alias("Max")]


def compute_eda_per_type(
    target_path: str,
    start_date: str,
    end_date: str,
    eda_type: str,
    freq: str,
    crash_share: float,
    calibration_frac: float,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, str]]:
    annualised_scaling_factor = pd.to_timedelta("360D") // pd.to_timedelta(freq)
    date_range = pd.date_range(start=start_date, end=end_date, inclusive="left")
    columns_mapping = {"rv": "RV"}
    paths = [
        path
        for date in date_range
        for path in Path(target_path).glob(
            f"*/*/{eda_type}/{date.strftime(DATE_FORMAT)}"
        )
    ]
    tmp = None
    drawdown = None

    if eda_type == "spot":
        # one scan per file, cast to one schema: mid_price[0] is Float32 on some days and Float64 on others, which
        # makes a single scan over all files fail (as in DataReader)
        tmp = pl.concat(
            [
                _standardise_timestamp(pl.scan_parquet(path).select(
                    [
                        pl.col("timestamp"),
                        pl.col("symbol").cast(pl.Utf8).alias("underlying_name"),
                        pl.col("mid_price[0]").cast(pl.Float64, strict=False).alias("underlying_price"),
                    ]
                ))
                for path in paths
            ],
            how="vertical_relaxed",
        )
        tmp = tmp.filter(_kept_assets())
        tmp = tmp.with_columns(
            pl.col("underlying_name")
            .str.replace("USDT", "/USDT")
            .alias("underlying_name")
        )
        tmp = tmp.sort(["underlying_name", "timestamp"])
        tmp = tmp.with_columns(
            pl.col("underlying_price")
            .log()
            .diff()
            .over("underlying_name")
            .alias("log_returns")
        )
        tmp = tmp.sort(["underlying_name", "timestamp"])
        tmp = tmp.group_by_dynamic(
            index_column="timestamp", every="1m", group_by="underlying_name"
        )
        tmp = tmp.agg(pl.col("log_returns").sum().alias("log_returns"))

        drawdown = add_drawdown_dummy(
            df=tmp,
            freq="1h",
            crash_share=crash_share,
            calibration_frac=calibration_frac,
        )
        drawdown = drawdown.lazy().select(
            ["timestamp", "drawdown", "drawdown_dummy"]
        )
        drawdown = drawdown.with_columns(pl.lit("").alias("underlying_name"))
        drawdown = drawdown.sort("underlying_name")
        drawdown = drawdown.group_by("underlying_name").agg(
            _stat_expressions("drawdown", pl.sum("drawdown_dummy"))
        )
        drawdown = drawdown.with_columns(
            [
                pl.lit("Drawdowns").alias("feature"),
                pl.lit("Aggregated").alias("eda_type"),
            ]
        )

        tmp = tmp.sort(["underlying_name", "timestamp"])
        tmp = tmp.drop_nulls("log_returns")
        tmp = tmp.group_by_dynamic(
            index_column="timestamp",
            every=freq,
            closed="left",
            label="left",
            group_by="underlying_name",
        )
        tmp = tmp.agg((pl.col("log_returns") ** 2).sum().alias("rv"))
        tmp = tmp.with_columns((pl.col("rv") * annualised_scaling_factor).alias("rv"))

    elif eda_type == "perpetuals":
        tmp = pl.concat(
            [
                pl.scan_parquet(path).select(
                    ["timestamp", "underlying_name"]
                    + [
                        pl.col(name).cast(pl.Float64, strict=False)
                        for name in (
                            "underlying_price",
                            "price",
                            "open_interest",
                        )
                    ]
                )
                for path in paths
            ],
            how="vertical_relaxed",
        )
        tmp = tmp.filter(_kept_assets())
        tmp = tmp.with_columns(
            pl.col("underlying_name")
            .str.replace("USDT", "/USDT")
            .alias("underlying_name")
        )
        columns_mapping.update({"perp_basis": "Basis"})
        tmp = tmp.with_columns(
            (pl.col("underlying_price").sub(pl.col("price"))).alias(
                "perp_basis"
            )
        )
        tmp = tmp.with_columns(
            pl.col("perp_basis") / (pl.col("underlying_price")).alias("perp_basis")
        )
        # same construction as DataReader: signed log change in open interest from the end of one bar to the
        # end of the next (missing after a gap), and the average basis over the bar
        tmp = tmp.sort(["underlying_name", "timestamp"])
        tmp = tmp.filter(pl.col("open_interest") > 0)
        tmp = tmp.group_by_dynamic(
            index_column="timestamp",
            every=freq,
            closed="left",
            label="left",
            group_by="underlying_name",
        )
        tmp = tmp.agg(
            [
                pl.col("open_interest").last().alias("open_interest"),
                pl.col("perp_basis").mean().alias("perp_basis"),
            ]
        )
        tmp = tmp.sort(["underlying_name", "timestamp"])
        consecutive = pl.col("timestamp").diff().over("underlying_name") == pl.duration(
            milliseconds=int(pd.to_timedelta(freq).total_seconds() * 1000)
        )
        tmp = tmp.with_columns(
            pl.when(consecutive)
            .then(pl.col("open_interest").log().diff().over("underlying_name"))
            .otherwise(None)
            .alias("oi_change")
        )
        tmp = tmp.select(["underlying_name", "timestamp", "oi_change", "perp_basis"])
        columns_mapping.update({"oi_change": "OI"})

    try:
        present = tmp.collect_schema().names()
        tmp = tmp.rename({k: v for k, v in columns_mapping.items() if k in present})
        tmp = tmp.unpivot(
            on=tmp.collect_schema().names()[2:],
            index=["underlying_name", "timestamp"],
            variable_name="feature",
            value_name="value",
        )
        tmp = tmp.sort(["underlying_name", "feature"])
        tmp = tmp.group_by(["underlying_name", "feature"]).agg(
            _stat_expressions("value", pl.len())
        )
        eda_type_label = {"spot": "Underlying", "perpetuals": "Perps"}[eda_type]
        tmp = (
            tmp.with_columns(pl.lit(eda_type_label).alias("eda_type"))
            .collect()
            .to_pandas()
        )
        tmp = pd.pivot(
            tmp,
            index=["eda_type", "feature"],
            columns="underlying_name",
            values=EDA_STATS,
        ).swaplevel(axis=1, i=0, j=1)
    except (pl.exceptions.ColumnNotFoundError, pl.exceptions.ComputeError):
        pass

    if eda_type == "spot" and drawdown is not None:
        drawdown_df = drawdown.collect().to_pandas()
        drawdown_df = pd.pivot(
            drawdown_df,
            index=["eda_type", "feature"],
            columns="underlying_name",
            values=EDA_STATS,
        ).swaplevel(axis=1, i=0, j=1)
        return tmp, drawdown_df, eda_type

    return tmp


def svix_summary(target_path: str, start_date: str, end_date: str, freq: str, underlyings=None,
                 cache_dir: Optional[str] = None, n_jobs: int = 1) -> Optional[pd.DataFrame]:
    """
    Descriptive statistics of the crypto SVIX at 1 day, 1 week and 1 month, on bars of `freq`: the same series as the
    network's SVIX nodes (DataProcessing.svix_series: at each bar, the equally weighted average of the SVIX of the
    underlyings whose option chains are available), in percent. Rows svix_1d / svix_7d / svix_30d; columns EDA_STATS
    (Total: bars with a value). None when there is no option chain.
    """
    date_range = pd.date_range(start=start_date, end=end_date, inclusive="left")
    paths = [path for date in date_range
             for path in Path(target_path).glob(f"*/*/options/{date.strftime(DATE_FORMAT)}")]
    if not paths:
        return None
    svix = svix_series(paths, freq=freq, underlyings=underlyings, cache_dir=cache_dir, n_jobs=n_jobs)
    if svix is None:
        return None
    svix = 100 * svix                                            # annualised volatility in percent
    return pd.DataFrame({"Total": svix.notna().sum(), "Mean": svix.mean(), "Min": svix.min(),
                         "P25": svix.quantile(0.25), "P50": svix.quantile(0.50), "P75": svix.quantile(0.75),
                         "Max": svix.max()})[EDA_STATS]


SVIX_TABLE_LABELS = {"svix_1d": "1d", "svix_7d": "1w", "svix_30d": "1m"}
EDA_TABLE_CAPTION = ("Descriptive statistics of the underlying, options, and perpetual futures market variables "
                     "computed at an hourly frequency. Perct. stands for percentile.")
EDA_TABLE_LABEL = "tab:summary_eda_project4"


def eda_to_latex(table: pd.DataFrame, options: Optional[pd.DataFrame] = None,
                 caption: str = EDA_TABLE_CAPTION, label: str = EDA_TABLE_LABEL) -> str:
    """
    The summary table in LaTeX: one block per crypto pair (Underlying: RV; Perps: OI, Basis), then the crypto SVIX
    once for the market (Options), then the aggregated drawdowns. Total is a count (observations; for the drawdowns,
    hours in the crash state); Mean, Min, the 25th / 50th / 75th percentiles and Max have two decimals. The
    \\multirow heights follow the rows present.
    Preamble: booktabs, multirow, float, amsmath, adjustbox.
    """
    market_features = {"Underlying": ["RV"], "Perps": ["OI", "Basis"]}
    count = lambda x: f"{x:,.0f}"
    num = lambda x: f"{x:.2f}"
    cells = lambda row: [count(row["Total"])] + [num(row[stat]) for stat in EDA_STATS[1:]]
    n_columns = 3 + len(EDA_STATS)
    latex = StringIO()
    latex.write(r"\begin{table}[H]" + "\n")
    latex.write(r"    \centering" + "\n")
    latex.write(r"    \normalsize" + "\n")
    latex.write(r"    \begin{adjustbox}{max width=\textwidth}" + "\n")   # shrinks only when wider than the text
    latex.write(r"    \begin{tabular}{lll" + "r" * len(EDA_STATS) + "}\n")
    latex.write(r"    \toprule" + "\n")
    latex.write(r"        Crypto Pair & Market & Feature & "
                + " & ".join(EDA_STAT_HEADERS[stat] for stat in EDA_STATS) + r" \\" + "\n")
    latex.write(r"        \midrule" + "\n")
    for market in MARKETS:
        # the rows actually present for this pair, grouped by market type
        blocks = []
        for market_type, features in market_features.items():
            rows = []
            for feature in features:
                try:
                    row = table.loc[(market_type, feature), market]
                except KeyError:
                    continue
                rows.append([feature] + cells(row))
            if rows:
                blocks.append((market_type, rows))
        if not blocks:
            continue
        n_rows = sum(len(rows) for _, rows in blocks)
        first_of_market = True
        for block_idx, (market_type, rows) in enumerate(blocks):
            for row_idx, values in enumerate(rows):
                pair = rf"\multirow{{{n_rows}}}{{*}}{{{market}}}" if first_of_market else ""
                kind = rf"\multirow{{{len(rows)}}}{{*}}{{{market_type}}}" if row_idx == 0 else ""
                latex.write(f"{pair} & {kind} & " + " & ".join(values) + r" \\" + "\n")
                first_of_market = False
            if block_idx < len(blocks) - 1:
                latex.write(rf"\cline{{2-{n_columns}}}" + "\n")
        latex.write(r"\midrule" + "\n")
    if options is not None and len(options):
        rows = [(f, r) for f, r in options.iterrows() if f in SVIX_TABLE_LABELS]
        for idx, (feature, row) in enumerate(rows):
            kind = rf"\multirow{{{len(rows)}}}{{*}}{{Options}}" if idx == 0 else ""
            name = rf"$\text{{Crypto SVIX}}_{{0\rightarrow {SVIX_TABLE_LABELS[feature]}}}$"
            latex.write(f"& {kind} & {name} & " + " & ".join(cells(row)) + r" \\" + "\n")
        latex.write(r"\midrule" + "\n")
    try:
        row = table.loc[("Aggregated", "Drawdowns"), MARKETS[0]]
        latex.write("& Aggregated & Drawdowns & " + " & ".join(cells(row)) + r" \\" + "\n")
    except KeyError:
        pass
    latex.write(r"\bottomrule" + "\n")
    latex.write("\n")
    latex.write(r"    \end{tabular}" + "\n")
    latex.write(r"    \end{adjustbox}" + "\n")
    latex.write(r"    \caption{" + caption + "}" + "\n")
    latex.write(r"    \label{" + label + "}" + "\n")
    latex.write(r"\end{table}" + "\n")
    return latex.getvalue()


def eda_table(
    target_path: str,
    start_date: str,
    end_date: str,
    freq: str,
    crash_share: float,
    calibration_frac: float,
    svix_underlyings=None,
    svix_cache_dir: Optional[str] = None,
    cpu_count: int = 1,
) -> str:
    """
    Descriptive statistics of every series of the network (spot RV, perpetuals OI change and basis per pair, the crypto
    SVIX at three maturities when option chains exist) and of the aggregated drawdown, at bars of `freq`. Written as a
    LaTeX table to tables/summary.tex. Returns its path.
    """
    eda_types = ["spot", "perpetuals"]
    eda_tables = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = executor.map(
            lambda data_type: compute_eda_per_type(
                target_path,
                start_date,
                end_date,
                data_type,
                freq,
                crash_share,
                calibration_frac,
            ),
            eda_types,
        )
        for result in results:
            if isinstance(result, Tuple):
                if result[-1] == "spot":
                    tmp, drawdown, _ = result
                    drawdown_stacked = drawdown.stack().reset_index([-2, -1])
                    drawdown_list = [
                        drawdown_stacked.assign(underlying_name=underlying_name)   # MARKETS already has the slash
                        for underlying_name in MARKETS
                    ]
                    drawdown_concat = pd.concat(drawdown_list).reset_index()
                    drawdown_pivoted = pd.pivot(
                        drawdown_concat,
                        index=["eda_type", "feature"],
                        columns=["underlying_name", "level_2"],
                        values="",
                    )
                    result = pd.concat([tmp, drawdown_pivoted])
            eda_tables.append(result)

    underlying_idx = pd.MultiIndex.from_product([["Underlying"], ["RV"]])
    perps_idx = pd.MultiIndex.from_product([["Perps"], ["OI", "Basis"]])
    drawdown_idx = pd.MultiIndex.from_product([["Aggregated"], ["Drawdowns"]])
    columns_idx = pd.MultiIndex.from_product(
        [MARKETS, EDA_STATS]
    )

    master_eda_table = pd.concat(
        [
            tbl.loc[:, columns_idx]
            for tbl in eda_tables
            if isinstance(tbl, pd.DataFrame)
        ]
    )
    master_eda_table_idx = underlying_idx.append(perps_idx).append(drawdown_idx)
    master_eda_table_idx = master_eda_table_idx.intersection(master_eda_table.index)
    master_eda_table = master_eda_table.loc[master_eda_table_idx, :]
    master_eda_table.index.names = ["", ""]
    master_eda_table.columns.names = ["", ""]

    options = svix_summary(target_path, start_date, end_date, freq, underlyings=svix_underlyings,
                           cache_dir=svix_cache_dir, n_jobs=cpu_count)
    latex_table = eda_to_latex(master_eda_table, options)
    path = Path("tables") / "summary.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex_table, encoding="utf-8")
    print(f"[eda] summary table saved to tables/summary.tex"
          + ("" if options is not None else " (no option chain found: no Options block)"))
    return str(Path("tables") / "summary.tex")


def plot_transfer_entropy_network(
    te_matrix: pd.DataFrame,
    top_k_edges_per_node: Optional[int] = None,
    show_legend: bool = True,
) -> Tuple[go.Figure, list]:
    labels = te_matrix.index.tolist()
    g = nx.DiGraph()
    for node in labels:
        g.add_node(node)
    for source in labels:
        for target in labels:
            if source != target:
                te = te_matrix.loc[source, target]
                if np.isfinite(te) and te > 0:
                    g.add_edge(source, target, weight=te)

    g_sparse = nx.DiGraph()
    g_sparse.add_nodes_from(g.nodes())
    for node in g.nodes():
        strongest = sorted(
            g.out_edges(node, data="weight"), key=lambda e: -e[2]
        )[:top_k_edges_per_node]
        for u, v, w in strongest:
            g_sparse.add_edge(u, v, weight=w)
    g = g_sparse
    slash_symbols = [s.replace("USDT", "/USDT") for s in SYMBOLS] + [MARKET_LABEL]

    def symbol_of(lbl: str) -> str:
        return next((s for s in slash_symbols if lbl.startswith(s)), lbl)

    ordered_labels = sorted(labels, key=lambda l: (symbol_of(l), l))
    pos = nx.circular_layout(ordered_labels)

    symbols_in_order = list(dict.fromkeys(symbol_of(l) for l in ordered_labels))
    palette = px.colors.qualitative.Plotly
    color_by_symbol = {
        s: palette[i % len(palette)] for i, s in enumerate(symbols_in_order)
    }
    edge_traces = []
    arrow_annotations = []
    max_te = max([g[u][v]["weight"] for u, v in g.edges()], default=1.0)

    def bezier_curve(x0, y0, x1, y1, control_offset_x, control_offset_y, n=40):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = mx + control_offset_x, my + control_offset_y
        t = np.linspace(0, 1, n)
        xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t**2 * x1
        ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t**2 * y1
        return xs, ys

    for source, target in g.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        te = g[source][target]["weight"]
        is_bidirectional = g.has_edge(target, source)
        if is_bidirectional:
            u, v = sorted([source, target])
            ux, uy = pos[u]
            vx, vy = pos[v]
            dx_c, dy_c = vx - ux, vy - uy
            length_c = max((dx_c**2 + dy_c**2) ** 0.5, 1e-6)
            perp_x, perp_y = -dy_c / length_c, dx_c / length_c
            sign = 1 if (source, target) == (u, v) else -1
            control_offset_x = sign * 0.15 * length_c * perp_x
            control_offset_y = sign * 0.15 * length_c * perp_y
        else:
            control_offset_x = control_offset_y = 0.0

        xs, ys = bezier_curve(x0, y0, x1, y1, control_offset_x, control_offset_y)
        edge_traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(width=1 + 4 * te / max_te, color="rgba(0,0,0,0.45)"),
                hoverinfo="text",
                text=f"{source} \u2192 {target}<br>TE = {te:.4f}",
                showlegend=False,
            )
        )
        tail_idx, head_idx = -6, -3
        arrow_annotations.append(
            dict(
                x=xs[head_idx],
                y=ys[head_idx],
                ax=xs[tail_idx],
                ay=ys[tail_idx],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=1 + 2 * te / max_te,
                arrowcolor="rgba(0,0,0,0.6)",
            )
        )

    node_trace_list = []
    for i, sym in enumerate(symbols_in_order):
        sym_labels = [n for n in labels if symbol_of(n) == sym]
        node_trace_list.append(
            go.Scatter(
                x=[pos[n][0] for n in sym_labels],
                y=[pos[n][1] for n in sym_labels],
                mode="markers",
                hoverinfo="text",
                text=sym_labels,
                textfont=dict(size=3 * LABEL_AXIS_FONT_SIZE),
                name=sym,
                legendgroup=sym,
                # the legend names the assets; the option nodes are labelled on the figure (Crypto SVIX)
                showlegend=show_legend and sym != MARKET_LABEL,
                marker=dict(
                    size=NODE_SIZE,
                    line=dict(width=1, color="black"),
                    color=color_by_symbol[sym],
                ),
            )
        )

    # Node labels: the feature only (e.g. "OI"); the asset is given by the node colour and the legend. Labels are
    # placed outside the circle and anchored away from it, so they never sit on a node or on the edges. "Perps" is
    # dropped: OI and Basis are perpetuals features by construction, RV is the spot one.
    def short_name(n: str) -> str:
        return n[len(symbol_of(n)):].strip().replace("Perps ", "").replace("<br>", " ")

    label_traces = []
    for n in labels:
        x, y = pos[n]
        r = max((x ** 2 + y ** 2) ** 0.5, 1e-9)
        lx, ly = x / r * 1.12, y / r * 1.12
        # text grows away from the circle: to the left of left-hand nodes, above the top ones, and so on
        horizontal = "left" if x < -0.3 else "right" if x > 0.3 else "center"
        vertical = "top" if y > 0.3 else "bottom" if y < -0.3 else "middle"
        label_traces.append(go.Scatter(
            x=[lx], y=[ly], mode="text", text=[short_name(n)],
            textposition=f"{vertical} {horizontal}" if vertical != "middle" or horizontal != "center"
            else "middle center",
            textfont=dict(size=NODE_LABEL_SIZE, color="black"),
            hoverinfo="skip", showlegend=False))

    fig = go.Figure()
    for trace in edge_traces:
        fig.add_trace(trace)
    for trace in node_trace_list:
        fig.add_trace(trace)
    for trace in label_traces:
        fig.add_trace(trace)

    fig.update_layout(
        title=dict(text="Transfer Entropy Network", x=0.5, xanchor="center"),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            showline=False,
            range=[-1.75, 1.75],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            showline=False,
            scaleanchor="x",
            scaleratio=1,
            range=[-1.75, 1.75],
        ),
        annotations=arrow_annotations,
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=900,
        height=700,
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig, arrow_annotations


def add_subfig_annotations(
    parent_fig: go.Figure, sub_annotations: list, row: int, col: int
) -> None:
    subplot_ref = parent_fig.get_subplot(row=row, col=col)
    x_ref = subplot_ref.xaxis.plotly_name.replace("axis", "")
    y_ref = subplot_ref.yaxis.plotly_name.replace("axis", "")
    for ann in sub_annotations:
        ann_clean = {
            k: v
            for k, v in ann.items()
            if k not in ("xref", "yref", "axref", "ayref")
        }
        parent_fig.add_annotation(
            **ann_clean, xref=x_ref, yref=y_ref, axref=x_ref, ayref=y_ref
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script handling EDA generation and network visualisation."
    )
    parser.add_argument(
        "--target_path",
        type=str,
        default="./data_centre",
        help="Target directory to read data from.",
    )
    parser.add_argument(
        "--crash_date",
        type=str,
        default="2025-10-10",
        help="Day (YYYY-MM-DD, inside the sample) shown as the crash example. Default: 2025-10-10. Pass "
             "'auto' to use the day of the sample with the most hours in the crash state.",
    )
    parser.add_argument(
        "--non_crash_date",
        type=str,
        default=None,
        help="Day (YYYY-MM-DD, inside the sample) shown as the normal example. Default: a day drawn at random "
             "(with --seed) among the days at least three days away from any crash.",
    )
    parser.add_argument(
        "--start_date", type=str, default="2025-01-01", help="Start date"
    )
    parser.add_argument(
        "--end_date", type=str, default="2026-01-01", help="End date"
    )
    parser.add_argument(
        "--freq",
        type=str,
        default="5m",
        help="Bar size of the series (e.g. 5m).",
    )
    parser.add_argument(
        "--eda_type",
        type=str,
        default="visuals",
        help="Type of EDA to generate (visuals or table).",
    )
    parser.add_argument(
        "--te_lags",
        type=int,
        default=1,
        help="Lag (in bars) of the transfer entropy.",
    )
    parser.add_argument(
        "--te_surrogates",
        type=int,
        default=20,
        help="Shuffles of transfer entropy noise floor (0 = raw TE).",
    )
    parser.add_argument(
        "--crash_share",
        type=float,
        default=0.1,
        help="Share of calibration bars in crash state.",
    )
    parser.add_argument(
        "--calibration_frac",
        type=float,
        default=0.3,
        help="First share of sample to set crash threshold.",
    )
    parser.add_argument(
        "--use_options",
        action="store_true",
        help="Add the three SVIX nodes (1 day, 1 week, 1 month) from the daily option chains, once for the market.",
    )
    parser.add_argument(
        "--svix_underlyings", type=str, nargs="+", default=None,
        help="Restrict the SVIX nodes to these underlyings (default: every asset with option chains; equally "
             "weighted over those available at each bar).",
    )
    parser.add_argument(
        "--svix_cache_dir", type=str, default="./svix_cache",
        help="Where the SVIX of each option file is cached (shared with main.py when it points to the same folder).",
    )
    parser.add_argument("--cpu_count", type=int, default=1, help="Processes for the SVIX computation.")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the random shuffles behind the transfer-entropy noise floor and of the random draw of the "
             "normal example day. With the same seed and the same data the figures are identical from one run to "
             "the next.",
    )
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.eda_type == "table":
        eda_table(
            args.target_path,
            args.start_date,
            args.end_date,
            args.freq,
            args.crash_share,
            args.calibration_frac,
            svix_underlyings=args.svix_underlyings,
            svix_cache_dir=args.svix_cache_dir,
            cpu_count=args.cpu_count,
        )
    elif args.eda_type == "visuals":
        data_reader_obj = DataReader(
            target_path=args.target_path,
            start_date=args.start_date,
            end_date=args.end_date,
            freq=args.freq,
            crash_share=args.crash_share,
            calibration_frac=args.calibration_frac,
            use_options=args.use_options,
            svix_underlyings=args.svix_underlyings,
            svix_cache_dir=args.svix_cache_dir,
            n_jobs=args.cpu_count,
        )
        label_reader_obj = (
            data_reader_obj
            if pd.to_timedelta(args.freq) == pd.to_timedelta("1h")
            else DataReader(
                target_path=args.target_path,
                start_date=args.start_date,
                end_date=args.end_date,
                freq="1h",
                crash_share=args.crash_share,
                calibration_frac=args.calibration_frac,
            )
        )
        # --- the two example days -------------------------------------------------------------------------
        # A day outside the sample has no data, which leaves its two panels empty; so the days are checked,
        # and chosen from the crash state when they are not given.
        state = label_reader_obj.drawdown[["drawdown_dummy", "scaled_drawdown"]].copy()
        state.index = pd.DatetimeIndex(state.index).tz_localize(None) if state.index.tz is not None else state.index
        crash_hours = state["drawdown_dummy"].resample("1D").sum()
        known = state["drawdown_dummy"].resample("1D").count() > 0
        crash_hours = crash_hours[known]
        depth = state["scaled_drawdown"].abs().resample("1D").mean()[known]
        if args.crash_date is None or str(args.crash_date).lower() == "auto":
            if crash_hours.max() <= 0:
                raise ValueError("No crash in the sample: pass --crash_date, or use a longer sample.")
            args.crash_date = str(crash_hours.idxmax().date())
        non_crash_note = "given on the command line"
        if args.non_crash_date is None:
            # drawn at random (seed --seed) among the days with no crash hour within three days on either side; if
            # there is none, among the days without a crash hour
            near_crash = (crash_hours > 0).astype(float).rolling(7, center=True, min_periods=1).max() > 0
            far = bool((~near_crash).any())
            calm = depth[~near_crash] if far else depth[crash_hours == 0]
            calm = calm[calm.index.normalize() != pd.Timestamp(args.crash_date).normalize()]
            if calm.empty:
                raise ValueError("No day without a crash in the sample: pass --non_crash_date.")
            eligible = sorted(calm.index)
            pick = eligible[int(np.random.default_rng(args.seed).integers(len(eligible)))]
            args.non_crash_date = str(pd.Timestamp(pick).date())
            non_crash_note = (f"drawn at random with seed {args.seed} from {len(eligible)} eligible days: "
                              + ("no crash hour within three days" if far else
                                 "days without a crash hour, as no day is three days away from a crash"))
        sample_days = pd.date_range(args.start_date, args.end_date, inclusive="left").normalize()
        for name, day in (("--crash_date", args.crash_date), ("--non_crash_date", args.non_crash_date)):
            if pd.Timestamp(day).normalize() not in sample_days:
                raise ValueError(f"{name} {day} is outside the sample ({args.start_date} to {args.end_date}, end "
                                 f"excluded), so there is nothing to draw for it.")
        for name, day in (("crash", args.crash_date), ("normal", args.non_crash_date)):
            hours = int(crash_hours.get(pd.Timestamp(day), 0))
            print(f"[eda] {name} example day: {day} ({hours} hours in the crash state"
                  + (f"; {non_crash_note})" if name == "normal" else ")"))

        figure_title = {"rv": "Realised Volatility"}

        for col_idx, uncertainty_type in enumerate(["rv"]):
            # Setup a clean 2-column, 3-row layout:
            # Row 1: Crash Date Network (Col 1) | Crash Date Partial Corr Heatmap (Col 2)
            # Row 2: Non-Crash Date Network (Col 1) | Non-Crash Date Partial Corr Heatmap (Col 2)
            # Row 3: Spectral Radius Series (Spans both Col 1 & 2)
            main_fig = make_subplots(
                rows=3,
                cols=2,
                specs=[
                    [{}, {}],
                    [{}, {}],
                    [{"colspan": 2}, None],
                ],
                row_heights=[0.35, 0.35, 0.30],
                vertical_spacing=0.10,
                horizontal_spacing=0.10,
                subplot_titles=(
                    f"Transfer-Entropy Network, Crash Day ({args.crash_date})",
                    f"Partial Correlations, Crash Day ({args.crash_date})",
                    f"Transfer-Entropy Network, Normal Day ({args.non_crash_date})",
                    f"Partial Correlations, Normal Day ({args.non_crash_date})",
                    "Correlation Spectral Radius (7-Day Mean); Shaded: Days in the Crash State",
                ),
            )

            network_table = (
                data_reader_obj.network_table.collect()
                .to_pandas()
                .set_index(["underlying_name", "timestamp"])
            )
            network_table = (
                network_table.stack()
                .reset_index([0, -1])
                .rename(columns={"level_2": "features", 0: "values"})
            )
            network_table = pd.pivot(
                network_table,
                columns=["underlying_name", "features"],
                values="values",
            )
            # the SVIX nodes are rows of the pseudo-asset MARKET_NODE: drop the empty (asset, feature) pairs
            # a fixed column order (the row order coming out of polars is not deterministic, and the shuffles of the
            # noise floor follow the column order): the same data and seed give the same networks
            network_table = network_table.dropna(axis=1, how="all").sort_index(axis=1).ffill().bfill()

            # --- Spectral Radius Visualisation ---
            # One value per calendar day: the largest eigenvalue of the correlation matrix of that day's bars.
            # Days are grouped by date, so a sample with a few missing bars (the number of rows is then not a
            # multiple of the bars per day) is handled; a day with fewer than half its bars is left out.
            bars_per_day = data_reader_obj.intraday_periods
            daily_radius = {}
            for day, block in network_table.groupby(network_table.index.normalize()):
                if len(block) < 0.5 * bars_per_day:
                    continue
                values = block.to_numpy(dtype=np.float64)
                values = values[:, values.std(axis=0, ddof=1) > 1e-12]      # a constant series has no correlation
                if values.shape[1] < 2:
                    continue
                daily_radius[day] = float(np.linalg.eigvalsh(np.corrcoef(values, rowvar=False))[-1])
            spectral_radius_series = pd.Series(daily_radius).sort_index()
            n_days = network_table.index.normalize().nunique()
            if len(spectral_radius_series) < n_days:
                print(f"[eda] spectral radius: {n_days - len(spectral_radius_series)} of {n_days} days left out "
                      f"(fewer than {bars_per_day // 2} bars)")
            expected = n_days * bars_per_day
            if len(network_table) != expected:
                print(f"[eda] note: {len(network_table)} bars for {n_days} days ({expected} expected at "
                      f"{bars_per_day} per day): {expected - len(network_table)} bars are missing from the data")
            spectral_radius_series = spectral_radius_series.rolling(
                7, min_periods=1
            ).mean()

            main_fig.add_trace(
                go.Scatter(
                    x=spectral_radius_series.index.to_pydatetime(),
                    y=spectral_radius_series.values,
                    name="Correlation Spectral Radius",
                    mode="lines",
                    line=dict(width=2.5, color="navy"),
                    showlegend=False,
                ),
                row=3,
                col=1,
            )

            weekly_drawdown = (
                label_reader_obj.drawdown["drawdown_dummy"]
                .resample("1D")
                .max()
                .fillna(0)
            )
            weekly_drawdown.index = weekly_drawdown.index.to_pydatetime()
            starts = weekly_drawdown.index[
                (weekly_drawdown == 1)
                & (weekly_drawdown.shift(1, fill_value=0) == 0)
            ]
            ends = weekly_drawdown.index[
                (weekly_drawdown == 1)
                & (weekly_drawdown.shift(-1, fill_value=0) == 0)
            ]
            y_min = 0.9 * spectral_radius_series.min()
            y_max = 1.1 * spectral_radius_series.max()

            for start, end in zip(starts, ends):
                main_fig.add_shape(
                    type="rect",
                    x0=pd.Timestamp(start).to_pydatetime(),
                    x1=(pd.Timestamp(end) + pd.Timedelta(days=1)).to_pydatetime(),
                    y0=y_min,
                    y1=y_max,
                    fillcolor="yellow",
                    opacity=0.45,
                    line_width=0,
                    layer="below",
                    row=3,
                    col=1,
                )

            main_fig.update_xaxes(
                title_text="Date",
                row=3,
                col=1,
                showgrid=False,                 # plain white background: no grid
                zeroline=False,
                showline=True,
                linecolor="black",
                ticks="outside",
            )
            main_fig.update_yaxes(
                title_text="Spectral Radius (&#961;)",
                range=[y_min, y_max],
                row=3,
                col=1,
                showgrid=False,
                zeroline=False,
                showline=True,
                linecolor="black",
                ticks="outside",
            )

            # --- Networks & Partial Correlation Heatmaps ---
            for row_idx, date in enumerate(
                [args.crash_date, args.non_crash_date]
            ):
                target_row = row_idx + 1

                day_index = pd.DatetimeIndex(network_table.index)
                day_index = day_index.tz_localize(None) if day_index.tz is not None else day_index
                tmp_network = network_table.loc[
                    day_index.normalize() == pd.Timestamp(date), :
                ].copy()
                if len(tmp_network) < 30:
                    raise ValueError(f"Only {len(tmp_network)} bars on {date}: too few to estimate a network.")

                stds = tmp_network.std(numeric_only=True)
                valid_cols = stds[stds > 1e-8].index

                if len(valid_cols) == 0:
                    valid_cols = tmp_network.dropna(axis=1, how="all").columns

                tmp_network = tmp_network[valid_cols]

                te_table = transfer_entropy_matrix(
                    tmp_network,
                    lag=args.te_lags,
                    n_surrogates=args.te_surrogates,
                    seed=args.seed,             # the shuffles of the noise floor: same seed, same network
                )

                print(f"[eda] {uncertainty_type}, {date}: {int((te_table.to_numpy() > 0).sum())} edges above the noise "
                      f"floor, total weight {float(te_table.to_numpy().sum()):.6f} (seed {args.seed})")
                if not (te_table.to_numpy() > 0).any():
                    print(f"[eda] WARNING: no transfer-entropy edge on {date} ({len(tmp_network)} bars).")
                # transfer_entropy_matrix names each series "<asset>_<feature>" (e.g. "BTCUSDT_rv")
                slash_symbols = sorted((sym.replace("USDT", "/USDT") for sym in SYMBOLS), key=len, reverse=True)
                formatted_labels = []
                for col_name in te_table.index:
                    name = "_".join(str(x) for x in col_name) if isinstance(col_name, tuple) else str(col_name)
                    raw = next((sym for sym in sorted(SYMBOLS, key=len, reverse=True)
                                if name.startswith(sym + "_")), None)
                    asset, feat = (raw, name[len(raw) + 1:]) if raw else tuple((name.split("_", 1) + [""])[:2])
                    asset_clean = MARKET_LABEL if asset == MARKET_NODE else \
                        (asset.replace("USDT", "/USDT") if "/" not in asset else asset)
                    formatted_labels.append(f"{asset_clean} {FEATURE_NAME_MAPPING.get(feat, feat)}".strip())

                te_table.index = formatted_labels
                te_table.columns = formatted_labels

                # 1. Add Network Traces to Column 1
                te_fig, annotations = plot_transfer_entropy_network(
                    te_matrix=te_table,
                    show_legend=(row_idx == 0),
                    top_k_edges_per_node=None if args.te_surrogates else 2,
                )
                for trace in te_fig.data:
                    main_fig.add_trace(trace, row=target_row, col=1)

                main_fig.update_xaxes(
                    range=[-1.75, 1.75],
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    row=target_row,
                    col=1,
                )
                net_x = main_fig.get_subplot(row=target_row, col=1).xaxis.plotly_name.replace("axis", "")
                main_fig.update_yaxes(
                    range=[-1.75, 1.75],
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    scaleanchor=net_x,          # keep the circle a circle
                    scaleratio=1,
                    row=target_row,
                    col=1,
                )
                add_subfig_annotations(
                    main_fig, annotations, row=target_row, col=1
                )

                # 2. Add Partial Correlation Heatmap to Column 2
                np_vals = tmp_network.to_numpy(dtype=np.float64)
                np_centered = np_vals - np.mean(np_vals, axis=0)
                np_stds = np.std(np_vals, axis=0, ddof=1)
                np_stds[np_stds < 1e-8] = 1e-8
                np_std = np_centered / np_stds

                corr = (np_std.T @ np_std) / max(1, np_vals.shape[0] - 1)
                precision = np.linalg.pinv(corr, hermitian=True)
                diag_sqrt = np.sqrt(np.maximum(np.diag(precision), 1e-8))
                partial_corr = -precision / np.outer(diag_sqrt, diag_sqrt)
                np.fill_diagonal(partial_corr, 0.0)

                # heatmap labels: the option nodes are named by their feature only ("Crypto SVIX ..."), without the
                # market prefix that groups them (and colours them) in the network panel
                heatmap_labels = [lbl[len(MARKET_LABEL):].strip() if lbl.startswith(MARKET_LABEL) else lbl
                                  for lbl in formatted_labels]
                main_fig.add_trace(
                    go.Heatmap(
                        z=partial_corr,
                        x=heatmap_labels,
                        y=heatmap_labels,
                        colorscale="RdBu_r",
                        xgap=0.5,
                        ygap=0.5,
                        zmin=-1,
                        zmax=1,
                        colorbar=dict(
                            title="Partial<br>correlation",
                            len=0.3,
                            y=0.85,
                            thickness=14,
                        ),
                        showscale=(row_idx == 0),
                    ),
                    row=target_row,
                    col=2,
                )
                main_fig.update_xaxes(
                    tickangle=45,
                    tickfont=dict(size=11),
                    showticklabels=(row_idx == 1),      # the two heatmaps share their labels
                    row=target_row,
                    col=2,
                )
                main_fig.update_yaxes(
                    tickfont=dict(size=11),
                    autorange="reversed",               # first series at the top, as in a matrix
                    row=target_row,
                    col=2,
                )

            main_fig.update_layout(
                title=dict(
                    text=f"Network Structure and Correlation Spectral Radius: {figure_title[uncertainty_type]}",
                    x=0.5,
                    xanchor="center",
                    y=0.985,
                    yanchor="top",
                    # the title must fit the page width: about 60 characters across 1400 px
                    font=dict(size=min(TITLE_FONT_SIZE, 30)),
                ),
                # one legend for both networks, centred just under the first network panel (row 1, column 1)
                legend=dict(orientation="h",
                            x=sum(main_fig.get_subplot(row=1, col=1).xaxis.domain) / 2, xanchor="center",
                            y=main_fig.get_subplot(row=1, col=1).yaxis.domain[0] - 0.004, yanchor="top",
                            font=dict(size=13)),
                margin=dict(t=120, l=150, r=110, b=80),
                width=1400,
                height=1600,
                paper_bgcolor="white",
                plot_bgcolor="white",
            )

            main_fig.write_image(
                f"./figures/{uncertainty_type}_eda.pdf", format="pdf"
            )
    else:
        raise TypeError(
            "EDA type is not recognised. Run this script with a known type."
        )