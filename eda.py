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
    _standardise_timestamp, _svix_for_file, _svix_variance_for_slice, SVIX_COLUMNS, EXCLUDED_ASSETS, \
    _fix_linear_option_units, _after_perp_burn_in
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
    info: Optional[dict] = None,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, str]]:
    """
    Descriptive statistics (EDA_STATS) of the series of one data type ('spot' or 'perpetuals') on bars of `freq`.
    `info`, when given, receives the first and last bar with data ('coverage': (first, last)) and, for 'spot', the
    number of bars of the aggregated index in the crash state ('crash_hours').
    """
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
        if info is not None:
            info["crash_hours"] = int(drawdown["drawdown_dummy"].fill_null(0).sum())
        drawdown = drawdown.lazy().select(
            ["timestamp", "drawdown", "drawdown_dummy"]
        )
        drawdown = drawdown.with_columns(pl.lit("").alias("underlying_name"))
        drawdown = drawdown.sort("underlying_name")
        drawdown = drawdown.group_by("underlying_name").agg(
            _stat_expressions("drawdown", pl.col("drawdown").is_not_null().sum())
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
        tmp = _after_perp_burn_in(tmp)                       # as DataReader: start-up of the files left out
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

    if info is not None and tmp is not None:
        value_columns = [c for c in tmp.collect_schema().names() if c not in ("underlying_name", "timestamp")]
        span = (tmp.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in value_columns]))
                .select(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"))
                .collect())
        if span.height and span["first"][0] is not None:
            info["coverage"] = (pd.Timestamp(span["first"][0]), pd.Timestamp(span["last"][0]))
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
                 cache_dir: Optional[str] = None, n_jobs: int = 1, info: Optional[dict] = None) -> Optional[pd.DataFrame]:
    """
    Descriptive statistics of the crypto SVIX at 1 day, 1 week and 1 month, on bars of `freq`: the same series as the
    network's SVIX nodes (DataProcessing.svix_series: at each bar, the equally weighted average of the SVIX of the
    underlyings whose option chains are available), in percent. Rows svix_1d / svix_7d / svix_30d; columns EDA_STATS
    (Total: bars with a value). None when there is no option chain. `info`, when given, receives the first and last
    bar with a value ('coverage').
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
    if info is not None:
        valid = svix.dropna(how="all")
        if len(valid):
            info["coverage"] = (pd.Timestamp(valid.index[0]), pd.Timestamp(valid.index[-1]))
    return pd.DataFrame({"Total": svix.notna().sum(), "Mean": svix.mean(), "Min": svix.min(),
                         "P25": svix.quantile(0.25), "P50": svix.quantile(0.50), "P75": svix.quantile(0.75),
                         "Max": svix.max()})[EDA_STATS]


SVIX_TABLE_LABELS = {"svix_1d": "1d", "svix_7d": "1w", "svix_30d": "1m"}
# (market type, feature) -> (factor applied to Mean, Min, percentiles and Max; label in the Feature column). The
# factors are linear, so the percentiles of the scaled series are the scaled percentiles. Total is never scaled.
EDA_UNITS = {("Underlying", "RV"): (1.0, "RV (annualised)"),
             ("Perps", "OI"): (100.0, r"OI (\%)"),
             ("Perps", "Basis"): (1e4, "Basis (bp)"),
             ("Aggregated", "Drawdowns"): (100.0, r"Drawdown (\%)")}
EDA_TABLE_CAPTION = ("Descriptive statistics of the underlying, options, and perpetual futures market variables "
                     "computed at an hourly frequency. Perct. stands for percentile.")


def _caption_date(ts) -> str:
    return pd.Timestamp(ts).strftime("%d %B %Y").lstrip("0")


def eda_caption(freq: str = "1h", coverage: Optional[dict] = None, crash_hours: Optional[int] = None) -> str:
    """
    Caption of the summary table: what is measured and in which unit, the period covered by each data type (from
    `coverage`: {'spot' | 'perpetuals' | 'options': (first, last)}), and the number of bars in the crash state.
    """
    hourly = pd.to_timedelta(freq) == pd.to_timedelta("1h")
    parts = ["Descriptive statistics of the underlying, options, and perpetual futures market variables computed "
             + ("at an hourly frequency." if hourly else f"on bars of {freq}."),
             "RV is the annualised realised variance of spot returns, computed from 1-minute log returns;",
             "OI is the log change in perpetual futures open interest over the bar, in percent;",
             "Basis is the relative difference between the underlying and perpetual futures prices, in basis points;",
             "Crypto SVIX is the option-implied volatility, annualised, in percent;",
             "Drawdown is the drawdown of the equally weighted index from its maximum over the preceding 24 hours, "
             "in percent.",
             "Total is the number of " + ("hourly " if hourly else "") + "observations."]
    names = {"spot": "spot series", "perpetuals": "perpetual futures series", "options": "option-implied series"}
    spans = [f"{names[k]} from {_caption_date(v[0])} to {_caption_date(v[1])}"
             for k, v in (coverage or {}).items() if k in names and v]
    if spans:
        parts.append("The sample covers the " + ("; the ".join(spans)) + ".")
    if crash_hours is not None:
        parts.append(f"The market index is in the crash state for {crash_hours:,} "
                     + ("hours." if hourly else "bars."))
    parts.append("Perct. stands for percentile.")
    return " ".join(parts)
EDA_TABLE_LABEL = "tab:summary_eda_project4"


def eda_to_latex(table: pd.DataFrame, options: Optional[pd.DataFrame] = None,
                 caption: str = EDA_TABLE_CAPTION, label: str = EDA_TABLE_LABEL) -> str:
    """
    The summary table in LaTeX: one block per crypto pair (Underlying: RV; Perps: OI, Basis), then the crypto SVIX
    once for the market (Options), then the aggregated drawdowns. Total is the number of observations; Mean, Min,
    the 25th / 50th / 75th percentiles and Max have two decimals, in the units of EDA_UNITS (OI in percent, basis in
    basis points, drawdown in percent; RV and SVIX as computed). The
    \\multirow heights follow the rows present.
    Preamble: booktabs, multirow, float, amsmath, adjustbox.
    """
    market_features = {"Underlying": ["RV"], "Perps": ["OI", "Basis"]}
    count = lambda x: f"{x:,.0f}"
    num = lambda x: f"{x:.2f}"
    cells = lambda row, factor=1.0: [count(row["Total"])] + [num(factor * row[stat]) for stat in EDA_STATS[1:]]
    unit = lambda market_type, feature: EDA_UNITS.get((market_type, feature), (1.0, feature))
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
                factor, name = unit(market_type, feature)
                rows.append([name] + cells(row, factor))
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
        factor, name = unit("Aggregated", "Drawdowns")
        latex.write(f"& Aggregated & {name} & " + " & ".join(cells(row, factor)) + r" \\" + "\n")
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
    infos = {data_type: {} for data_type in eda_types}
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
                info=infos[data_type],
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

    options_info = {}
    options = svix_summary(target_path, start_date, end_date, freq, underlyings=svix_underlyings,
                           cache_dir=svix_cache_dir, n_jobs=cpu_count, info=options_info)
    coverage = {k: v["coverage"] for k, v in {**infos, "options": options_info}.items() if v.get("coverage")}
    for kind, (first, last) in coverage.items():
        print(f"[eda] {kind}: data from {first} to {last}")
    caption = eda_caption(freq, coverage, infos["spot"].get("crash_hours"))
    latex_table = eda_to_latex(master_eda_table, options, caption=caption)
    path = Path("tables") / "summary.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex_table, encoding="utf-8")
    print(f"[eda] summary table saved to tables/summary.tex"
          + ("" if options is not None else " (no option chain found: no Options block)"))
    return str(Path("tables") / "summary.tex")


# ======================================================================================================================
# SVIX diagnostics: where do the extreme values of the option-implied nodes come from?
# ======================================================================================================================

def _option_paths(target_path: str, start_date: str, end_date: str, underlyings=None) -> list:
    """Daily option-chain files <target>/<asset>/<year>/options/<date> in the sample, as svix_series selects them."""
    date_range = pd.date_range(start=start_date, end=end_date, inclusive="left")
    paths = [path for date in date_range
             for path in Path(target_path).glob(f"*/*/options/{date.strftime(DATE_FORMAT)}")]
    excluded = tuple(t.upper() for t in EXCLUDED_ASSETS)
    paths = [p for p in paths if not any(t in Path(p).parts[-4].upper() for t in excluded)]
    if underlyings:
        tickers = [str(u).upper() for u in underlyings]
        paths = [p for p in paths if any(t in Path(p).parts[-4].upper() for t in tickers)]
    return sorted(paths)


def _chain_snapshot(path, ts: pd.Timestamp, freq: str) -> pd.DataFrame:
    """The option chain of one file at bar `ts`: last quote of each contract up to the bar, carried forward within
    the day (as compute_svix), with bid and ask kept and the time each quote was recorded (`quote_time`)."""
    import pyarrow.parquet as pq
    available = set(pq.read_schema(str(path)).names)
    cols = [c for c in ("symbol", "timestamp", "type", "strike_price", "expiration", "underlying_price", "bid_price",
                        "ask_price", "mid_price") if c in available]
    df = pd.read_parquet(str(path), columns=cols)
    if "mid_price" not in df.columns:
        df["mid_price"] = (df["bid_price"] + df["ask_price"]) / 2
    df = _fix_linear_option_units(df)                  # as compute_svix: linear options back in USD
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["expiration"] = pd.to_datetime(df["expiration"], utc=True)
    df["quote_time"] = df["timestamp"]                 # when each quote was recorded, carried along with it
    df = df.set_index("timestamp").sort_index()
    out = df.groupby("symbol", group_keys=True).resample(pd.to_timedelta(freq)).last()
    if "symbol" in out.columns:
        out = out.drop(columns="symbol")
    out = out.groupby(level="symbol").ffill().reset_index()
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    snap = out[out["timestamp"] == ts].dropna(subset=["mid_price", "underlying_price", "strike_price", "expiration"])
    # the bar labelled ts holds the last quote up to its END (ts + freq): the age is measured from there
    return snap.assign(quote_age_h=(ts + pd.to_timedelta(freq) - snap["quote_time"]).dt.total_seconds() / 3600)


def _atm_vol_pct(chain: pd.DataFrame, forward: float, tenor_days: float) -> float:
    """Approximate at-the-money implied volatility, in percent (Brenner and Subrahmanyam, 1988:
    price ~ 0.4 F sigma sqrt(T)), from the mean mid price at the strike closest to the forward. It is tens of percent
    when prices are in USD, as the SVIX formula assumes, and a tiny fraction of a percent when they are in coin."""
    if chain.empty or tenor_days <= 0 or not np.isfinite(forward) or forward <= 0:
        return float("nan")
    strike = chain["strike_price"].iloc[(chain["strike_price"] - forward).abs().argmin()]
    price = chain.loc[chain["strike_price"] == strike, "mid_price"].mean()
    return 100 * float(price / (0.3989 * forward * np.sqrt(tenor_days / 360.0)))


def _expiry_details(snap: pd.DataFrame, ts: pd.Timestamp, max_days: float = 40.0) -> list:
    """Per expiry of a snapshot (up to `max_days`): the inputs of the SVIX variance and the quote checks."""
    rows = []
    if snap.empty:
        return rows
    for expiry, chain in snap.groupby("expiration"):
        tenor = (pd.Timestamp(expiry) - pd.Timestamp(ts)).total_seconds() / 86400.0
        if tenor <= 0 or tenor > max_days:
            continue
        forward = float(chain["underlying_price"].median())       # each expiry's own forward, as compute_svix
        otm = chain[((chain["type"] == "put") & (chain["strike_price"] <= forward)) |
                    ((chain["type"] == "call") & (chain["strike_price"] >= forward))]
        # the SVIX of the expiry without the quality checks, and whether compute_svix keeps it
        var = _svix_variance_for_slice(chain, forward, tenor / 360.0, 0.0, max_bad_share=1.0,
                                       atm_vol_range=(0.0, float("inf")))
        kept = _svix_variance_for_slice(chain, forward, tenor / 360.0, 0.0) is not None
        bound = np.where(otm["type"] == "call", forward, otm["strike_price"])
        bid = otm["bid_price"] if "bid_price" in otm else pd.Series(np.nan, index=otm.index)
        ask = otm["ask_price"] if "ask_price" in otm else pd.Series(np.nan, index=otm.index)
        rows.append({
            "expiry": str(pd.Timestamp(expiry)), "tenor_days": tenor, "otm_strikes": int(otm["strike_price"].nunique()),
            "kept": kept,
            "svix_expiry_pct": 100 * float(np.sqrt(var)) if var is not None and var > 0 else float("nan"),
            "atm_vol_pct": _atm_vol_pct(chain, forward, tenor),
            "zero_bid": int((bid.fillna(0) <= 0).sum()), "crossed": int((ask < bid).sum()),
            "above_bound": int((otm["mid_price"].to_numpy() > bound).sum()), "otm_quotes": int(len(otm)),
            # age of the quotes at the bar: compute_svix carries a contract's last quote forward for the rest of the
            # day, so a large age means the price was set when the underlying was elsewhere
            "median_age_h": float(otm["quote_age_h"].median()) if "quote_age_h" in otm and len(otm) else float("nan"),
            "max_age_h": float(otm["quote_age_h"].max()) if "quote_age_h" in otm and len(otm) else float("nan")})
    return rows


def svix_diagnostics(target_path: str, start_date: str, end_date: str, freq: str = "1h", underlyings=None,
                     cache_dir: Optional[str] = None, n_jobs: int = 1, threshold: float = 300.0, n_worst: int = 20,
                     n_unit_files: int = 10, out_path: str = "tables/svix_diagnostics.md") -> Optional[str]:
    """
    Where do the extreme values of the crypto SVIX come from? Writes `out_path` (Markdown) with
      1. per underlying and maturity: bars, median, 99th percentile, max and the share of bars above `threshold`
         (in percent), from the per-file SVIX (the same cache as the network nodes);
      2. price units per underlying: the approximate at-the-money implied volatility on `n_unit_files` evenly spaced
         days (tens of percent for prices in USD; a tiny fraction of a percent for prices in coin);
      3. the `n_worst` bars of the equally weighted SVIX: the value of every underlying at that bar, and for the
         underlying with the largest value, every expiry up to 40 days: maturity, strikes, the SVIX of that expiry
         alone, the approximate ATM volatility, zero bids, crossed quotes, prices above the no-arbitrage bound
         (call <= underlying, put <= strike), and the median and largest age of the quotes at that bar (stale
         quotes carried forward from earlier in the day).
    Nothing is changed in the data or in the network: this only reports.
    """
    paths = _option_paths(target_path, start_date, end_date, underlyings)
    if not paths:
        print("[svix_diagnostics] no option chain found")
        return None
    asset_of = lambda p: Path(p).parts[-4]
    if n_jobs and n_jobs > 1:
        from joblib import Parallel, delayed
        frames = Parallel(n_jobs=n_jobs)(delayed(_svix_for_file)(p, freq, cache_dir) for p in paths)
    else:
        frames = [_svix_for_file(p, freq, cache_dir) for p in paths]
    per_asset, file_of = {}, {}
    for p, f in zip(paths, frames):
        if f is None or not len(f):
            continue
        per_asset.setdefault(asset_of(p), []).append(f)
        file_of.setdefault(asset_of(p), {})[pd.Timestamp(f.index[0]).date()] = p
    per_asset = {a: (100 * pd.concat(fs)).groupby(level=0).mean().sort_index() for a, fs in sorted(per_asset.items())}
    for a, v in per_asset.items():
        v.index = pd.DatetimeIndex(v.index)
        v.index = v.index.tz_localize("UTC") if v.index.tz is None else v.index.tz_convert("UTC")
    f2 = lambda x: "n/a" if x is None or not np.isfinite(x) else f"{x:,.2f}"
    lines = ["# Crypto SVIX -- diagnostics of the extreme values", "",
             f"Sample {start_date} to {end_date}, bars of {freq}; {len(paths)} option files; values in percent "
             f"(annualised volatility). Threshold for 'extreme': {threshold:g}%.", "",
             "## 1. Per underlying and maturity", "",
             "| underlying | maturity | bars | median | 99th percentile | max | share above threshold |",
             "|---|---|---|---|---|---|---|"]
    for a, v in per_asset.items():
        for c in [c for c in SVIX_COLUMNS if c in v.columns]:
            x = v[c].dropna()
            if not len(x):
                continue
            lines.append(f"| {a} | {c} | {len(x):,} | {f2(x.median())} | {f2(x.quantile(0.99))} | {f2(x.max())} | "
                         f"{(x > threshold).mean():.2%} |")
    lines += ["", "## 2. Price units (approximate at-the-money implied volatility)", "",
              "Approximate at-the-money implied volatility from the option prices, in percent. Tens of percent "
              "means prices in USD (what the SVIX formula assumes); a tiny fraction of a percent means prices in "
              "units of the coin.", "", "| underlying | day | expiries | dropped by the quality checks | median ATM volatility (%) |",
              "|---|---|---|---|---|"]
    for a, files in file_of.items():
        days = sorted(files)
        picks = [days[int(i)] for i in np.linspace(0, len(days) - 1, min(n_unit_files, len(days)))]
        for d in dict.fromkeys(picks):
            try:
                snap = _chain_snapshot(files[d], pd.Timestamp(d) + pd.Timedelta(hours=12), freq)
                det = _expiry_details(snap, pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=12))
                vols = [r["atm_vol_pct"] for r in det if r["tenor_days"] >= 1 and np.isfinite(r["atm_vol_pct"])]
                lines.append(f"| {a} | {d} | {len(det)} | {sum(not r['kept'] for r in det)} | "
                             + (f"{np.median(vols):.4g}" if vols else "n/a") + " |")
            except Exception as exc:
                lines.append(f"| {a} | {d} | n/a | n/a | unreadable ({type(exc).__name__}) |")
    svix = svix_series(paths, freq=freq, underlyings=underlyings, cache_dir=cache_dir, n_jobs=1)
    lines += ["", f"## 3. The {n_worst} largest values of the equally weighted SVIX", ""]
    if svix is not None:
        svix = 100 * svix
        worst = svix.max(axis=1).dropna().sort_values(ascending=False).head(n_worst)
        lines += ["| bar | " + " | ".join(svix.columns) + " | value of each underlying (largest maturity value) |",
                  "|---|" + "---|" * len(svix.columns) + "---|"]
        details = []
        for ts in worst.index:
            each = {a: v.loc[ts].max() for a, v in per_asset.items() if ts in v.index and v.loc[ts].notna().any()}
            lines.append(f"| {ts} | " + " | ".join(f2(svix.loc[ts, c]) for c in svix.columns) + " | "
                         + ", ".join(f"{a}: {f2(x)}" for a, x in sorted(each.items(), key=lambda kv: -kv[1])) + " |")
            if each:
                culprit = max(each, key=each.get)
                path = file_of.get(culprit, {}).get(pd.Timestamp(ts).date())
                if path is not None:
                    details.append((ts, culprit, path))
        lines += ["", "### Expiries behind the largest values (underlying with the largest value at that bar)", "",
                  "| bar | underlying | expiry | kept | maturity (days) | OTM strikes | SVIX of the expiry | ATM volatility |"
                  " zero bids | crossed | above bound | OTM quotes | median quote age (h) | oldest quote (h) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for ts, culprit, path in details:
            try:
                for r in _expiry_details(_chain_snapshot(path, ts, freq), ts):
                    lines.append(f"| {ts} | {culprit} | {r['expiry']} | {'yes' if r['kept'] else 'no'} | {r['tenor_days']:.3f} | "
                                 f"{r['otm_strikes']} | "
                                 f"{f2(r['svix_expiry_pct'])} | {f2(r['atm_vol_pct'])} | "
                                 f"{r['zero_bid']} | {r['crossed']} | {r['above_bound']} | {r['otm_quotes']} | "
                                 f"{f2(r['median_age_h'])} | {f2(r['max_age_h'])} |")
            except Exception as exc:
                lines.append(f"| {ts} | {culprit} | unreadable ({type(exc).__name__}: {exc}) | | | | | | | | | | | |")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[svix_diagnostics] saved {out}")
    return str(out)


# ======================================================================================================================
# Open-interest diagnostics: are the largest hourly changes of open interest real or data errors?
# ======================================================================================================================

def _hourly_open_interest(target_path: str, start_date: str, end_date: str, freq: str = "1h") -> pd.DataFrame:
    """Open interest at the end of each bar of every perpetual (last positive value), and its signed log change
    from the previous bar (missing after a gap), as in compute_eda_per_type and DataReader."""
    date_range = pd.date_range(start=start_date, end=end_date, inclusive="left")
    paths = [path for date in date_range
             for path in Path(target_path).glob(f"*/*/perpetuals/{date.strftime(DATE_FORMAT)}")]
    if not paths:
        return pd.DataFrame(columns=["underlying_name", "timestamp", "open_interest", "oi_change"])
    tmp = pl.concat([pl.scan_parquet(path).select(["timestamp", "underlying_name",
                                                   pl.col("open_interest").cast(pl.Float64, strict=False)])
                     for path in paths], how="vertical_relaxed")
    tmp = tmp.filter(_kept_assets()).filter(pl.col("open_interest") > 0).sort(["underlying_name", "timestamp"])
    tmp = _after_perp_burn_in(tmp)                           # as DataReader: start-up of the files left out
    tmp = tmp.group_by_dynamic(index_column="timestamp", every=freq, closed="left", label="left",
                               group_by="underlying_name").agg(pl.col("open_interest").last())
    tmp = tmp.sort(["underlying_name", "timestamp"])
    step = pl.duration(milliseconds=int(pd.to_timedelta(freq).total_seconds() * 1000))
    tmp = tmp.with_columns(pl.when(pl.col("timestamp").diff().over("underlying_name") == step)
                           .then(pl.col("open_interest").log().diff().over("underlying_name"))
                           .otherwise(None).alias("oi_change"))
    return tmp.collect().to_pandas()


def oi_diagnostics(target_path: str, start_date: str, end_date: str, freq: str = "1h", threshold: float = 50.0,
                   n_worst: int = 20, out_path: str = "tables/oi_diagnostics.md") -> Optional[str]:
    """
    Writes `out_path` (Markdown): per perpetual, the number of bars, the share of bars whose open interest changes by
    more than `threshold` (log change in percent, as in the summary table) and how many of them are reversed at the
    next bar (a jump followed by a jump back of at least half its size, the signature of a bad print or a reset rather
    than a real flow); then the `n_worst` largest changes with the open interest before, at and after the bar.
    Nothing is changed in the data or in the network: this only reports.
    """
    oi = _hourly_open_interest(target_path, start_date, end_date, freq)
    if oi.empty:
        print("[oi_diagnostics] no perpetuals file found")
        return None
    oi = oi.sort_values(["underlying_name", "timestamp"]).reset_index(drop=True)
    oi["change_pct"] = 100 * oi["oi_change"]
    grp = oi.groupby("underlying_name")
    oi["oi_before"] = grp["open_interest"].shift(1)
    oi["oi_after"] = grp["open_interest"].shift(-1)
    oi["next_pct"] = grp["change_pct"].shift(-1)
    oi["reverted"] = (np.sign(oi["next_pct"]) == -np.sign(oi["change_pct"])) & \
                     (oi["next_pct"].abs() >= 0.5 * oi["change_pct"].abs())
    big = oi["change_pct"].abs() > threshold
    f2 = lambda x: "n/a" if x is None or not np.isfinite(x) else f"{x:,.2f}"
    lines = ["# Open interest -- diagnostics of the largest changes", "",
             f"Sample {start_date} to {end_date}, bars of {freq}; changes are signed log changes in percent, as in the "
             f"summary table. Threshold for 'large': {threshold:g}%. A large change is 'reversed' when the next bar "
             "moves back by at least half of it.", "",
             "## 1. Per perpetual", "",
             "| perpetual | bars | first bar | median absolute change | 99.9th percentile of absolute change | "
             "large changes | of which reversed |", "|---|---|---|---|---|---|---|"]
    for name, g in oi.groupby("underlying_name"):
        x = g["change_pct"].dropna().abs()
        b = big[g.index]
        lines.append(f"| {name} | {len(g):,} | {pd.Timestamp(g['timestamp'].iloc[0])} | {f2(x.median())} | "
                     f"{f2(x.quantile(0.999)) if len(x) else 'n/a'} | {int(b.sum())} | "
                     f"{int((b & g['reverted']).sum())} |")
    worst = oi.loc[oi["change_pct"].notna()].reindex(
        oi.loc[oi["change_pct"].notna(), "change_pct"].abs().sort_values(ascending=False).index).head(n_worst)
    lines += ["", f"## 2. The {n_worst} largest changes", "",
              "| perpetual | bar | open interest before | at the bar | after | change (%) | next change (%) | reversed |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in worst.iterrows():
        lines.append(f"| {r['underlying_name']} | {pd.Timestamp(r['timestamp'])} | {f2(r['oi_before'])} | "
                     f"{f2(r['open_interest'])} | {f2(r['oi_after'])} | {f2(r['change_pct'])} | {f2(r['next_pct'])} | "
                     f"{'yes' if r['reverted'] else 'no'} |")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[oi_diagnostics] saved {out}")
    return str(out)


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
        help="Type of EDA to generate: visuals, table, svix_diagnostics (where the extreme SVIX values come "
             "from; writes tables/svix_diagnostics.md) or oi_diagnostics (the largest changes of open interest; "
             "writes tables/oi_diagnostics.md).",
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
        "--te_edge_filter", type=str, default="quantile", choices=["quantile", "fdr", "bonferroni"],
        help="Edge test of the network panels, as in main.py: 'quantile' keeps an edge when its TE exceeds the 95%% "
             "quantile of its own shuffles; 'fdr' controls the false-discovery rate across the edges of each graph "
             "(Benjamini-Hochberg, the test of the reported graphs); 'bonferroni' the family-wise error rate. "
             "'fdr' and 'bonferroni' need many shuffles (e.g. --te_surrogates 1000).",
    )
    parser.add_argument("--te_fdr_q", type=float, default=0.05, help="Level of the fdr / bonferroni edge test.")
    parser.add_argument("--te_pvalue_method", type=str, default="empirical", choices=["empirical", "normal"],
                        help="Surrogate p-values of the edge test, as in main.py.")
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
    parser.add_argument("--svix_threshold", type=float, default=300.0,
                        help="svix_diagnostics: SVIX level (annualised, in percent) counted as extreme.")
    parser.add_argument("--oi_threshold", type=float, default=50.0,
                        help="oi_diagnostics: hourly change of open interest (log change, in percent) counted as large.")
    parser.add_argument("--svix_worst", type=int, default=20,
                        help="svix_diagnostics: number of largest values of the equally weighted SVIX examined.")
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

    if args.eda_type == "svix_diagnostics":
        svix_diagnostics(args.target_path, args.start_date, args.end_date, freq=args.freq,
                         underlyings=args.svix_underlyings, cache_dir=args.svix_cache_dir, n_jobs=args.cpu_count,
                         threshold=args.svix_threshold, n_worst=args.svix_worst)
    elif args.eda_type == "oi_diagnostics":
        oi_diagnostics(args.target_path, args.start_date, args.end_date, freq=args.freq, threshold=args.oi_threshold,
                       n_worst=args.svix_worst)
    elif args.eda_type == "table":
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
                    edge_filter=args.te_edge_filter,
                    fdr_q=args.te_fdr_q,
                    pvalue_method=args.te_pvalue_method,
                )
                edge_test = (f"{args.te_edge_filter} edge test" + ("" if args.te_edge_filter == "quantile"
                                                                   else f" at {args.te_fdr_q:g}")
                             + f", {args.te_surrogates} shuffles")
                print(f"[eda] {uncertainty_type}, {date}: {int((te_table.to_numpy() > 0).sum())} edges above the noise "
                      f"floor, total weight {float(te_table.to_numpy().sum()):.6f} ({edge_test}; seed {args.seed})")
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
                    text="Network Structure and Correlation Spectral Radius",   # the figure shows every node, not RV only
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