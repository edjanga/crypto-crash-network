import pdb
from io import StringIO
import polars as pl
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import networkx as nx
import torch
from config import SYMBOLS, LABEL_AXIS_FONT_SIZE, WIDTH, HEIGHT, TITLE_FONT_SIZE, FEATURE_NAME_MAPPING, DATE_FORMAT
from data_centre.DataProcessing import DataReader, add_drawdown_dummy
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Union, Tuple
from NetworkAnalysisTools.Models import transfer_entropy_matrix
from data_centre.DataProcessing import compute_svix
from pathlib import Path
import re

def compute_eda_per_type(target_path: str, start_date: str, end_date: str, eda_type: str, freq: str,
                         drawdown_threshold: float) -> \
        Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, str]]:
    annualised_scaling_factor = pd.to_timedelta('360D') // pd.to_timedelta('5min')
    tmp_path = f'{target_path}/*/{start_date[:4]}/{eda_type}'
    date_range = pd.date_range(start=start_date, end=end_date, inclusive='left')
    tmp = pl.scan_parquet(source=[f'{tmp_path}/{date.strftime(DATE_FORMAT)}' for date in date_range])
    columns_mapping = {'rv': 'RV', 'vov': 'VoV'}
    if eda_type == 'spot':
        tmp = tmp.select(['timestamp', 'symbol', 'mid_price[0]']).rename({'symbol': 'underlying_name',
                                                                          'mid_price[0]': 'underlying_price'})
        tmp = tmp.with_columns(pl.col('underlying_name').str.replace('USDT', '/USDT').alias('underlying_name'))
        tmp = tmp.sort(['underlying_name', 'timestamp'])
        tmp = tmp.with_columns(pl.col('underlying_price').log().diff().over('underlying_name').alias('log_returns'))
        tmp = tmp.sort(['underlying_name', 'timestamp'])
        tmp = tmp.group_by_dynamic(index_column='timestamp', every=freq, group_by='underlying_name')
        tmp = tmp.agg(pl.col('log_returns').sum().alias('log_returns'))
        drawdown = add_drawdown_dummy(df=tmp, freq=freq, threshold=drawdown_threshold)
        drawdown = drawdown.select(['timestamp', 'drawdown', 'drawdown_dummy'])
        drawdown = drawdown.with_columns(pl.lit('').alias('underlying_name'))
        drawdown = drawdown.sort('underlying_name')
        drawdown = drawdown.group_by('underlying_name').agg([pl.sum('drawdown_dummy').alias('Total'),
                                                             pl.col('drawdown').min().alias('Min'),
                                                             pl.col('drawdown').mean().alias('Mean'),
                                                             pl.col('drawdown').max().alias('Max')])
        drawdown = drawdown.with_columns([pl.lit('Drawdowns').alias('feature'),
                                          pl.lit('Aggregated').alias('eda_type')])
        tmp = tmp.sort(['underlying_name', 'timestamp'])
        tmp = tmp.drop_nulls('log_returns')
        tmp = tmp.group_by_dynamic(index_column='timestamp', every=freq, closed='left',
                                   label='left', group_by='underlying_name')
        tmp = tmp.agg([(pl.col('log_returns') ** 2).sum().alias('rv'),
                       (pl.col('log_returns') ** 4).sum().alias('vov')])
        tmp = tmp.with_columns([(pl.col('rv') * annualised_scaling_factor).alias('rv'),
                                (((2.0 / 3.0) * pl.col('vov')).sqrt() * annualised_scaling_factor).alias('vov')])
    elif eda_type == 'options':
        svix = None
        option_chain_paths = \
            [path
             for date in date_range
             for path in Path(target_path).glob(f'*/*/options/{date.strftime(DATE_FORMAT)}')]
        if len(option_chain_paths) > 0:
            svix = dict()
            for underlying_name in SYMBOLS[:1]:
                symbol_option_chain_paths = \
                    [option_chain_path for option_chain_path in option_chain_paths if underlying_name
                     in option_chain_path.parts]
                symbol_svix = []
                for chain in symbol_option_chain_paths:
                    symbol_svix.append(compute_svix(filepath=chain))
                svix[underlying_name] = \
                    pl.from_dataframe(pd.concat(symbol_svix)).with_columns(
                        pl.lit(underlying_name).alias('underlying_name')).lazy()
            svix = pl.concat(svix.values())
            svix = svix.sort('timestamp').group_by('timestamp').agg(pl.col(pl.Float64).mean())
            svix = \
                svix.unpivot(on=pl.col("^svix_.*$"), index=['timestamp'], variable_name='feature',
                             value_name='values')
            svix = \
                svix.group_by('feature').agg(pl.col('values').count().alias('Total'),
                                             pl.col('values').min().alias('Min'), pl.col('values').mean().alias('Mean'),
                                             pl.col('values').max().alias('Max'))
            svix = svix.with_columns(pl.col('feature').replace(FEATURE_NAME_MAPPING),
                                     # pl.lit('').alias('underlying_name'),
                                     # pl.lit('Options').alias('eda_type')
                                     )
            svix = svix.unpivot(index='feature', variable_name='level_2', value_name='')
            svix = svix.with_columns(pl.lit('Options').alias('eda_type'))
            svix = svix.collect().to_pandas()
    elif eda_type == 'perpetuals':
        tmp = tmp.with_columns(pl.col('underlying_name').str.replace('USDT', '/USDT').alias('underlying_name'))
        columns_mapping.update({'perp_basis': 'Basis'})
        tmp = tmp.with_columns((pl.col('underlying_price').sub(pl.col('price'))).alias('perp_basis'))
        tmp = \
            tmp.with_columns(pl.col('perp_basis') / (pl.col('underlying_price')).alias('perp_basis'))
        tmp = tmp.with_columns(
            [pl.col('open_interest').log().diff().over('underlying_name').alias('open_interest_change'),
             # pl.col('price').log().diff().over('underlying_name').alias('log_returns')
             ])
        tmp = tmp.sort(['underlying_name', 'timestamp'])
        tmp = tmp.drop_nulls(['open_interest_change'])  # , 'log_returns'
        tmp = tmp.group_by_dynamic(index_column='timestamp', every=freq, closed='left', label='left',
                                   group_by='underlying_name')
        tmp = \
            tmp.agg([(pl.col('open_interest_change') ** 2).sum().alias('rv'),
                     (pl.col('open_interest_change') ** 4).sum().alias('vov'),
                     # (pl.col('log_returns') ** 2).sum().alias('perps_rv'),
                     # (pl.col('log_returns') ** 4).sum().alias('perps_vov'),
                     (pl.col('perp_basis').mean()).alias('perp_basis')])
        tmp = tmp.with_columns(
            [(pl.col('rv') * annualised_scaling_factor).alias('rv'),
             (((2.0 / 3.0) * pl.col('vov')).sqrt() *
             annualised_scaling_factor).alias('vov'),
             # (pl.col('perps_rv') * self._annualised_scaling_factor).alias('perps_rv'),
             # (((2.0 / 3.0) * pl.col('perps_vov')).sqrt() *
             # self._annualised_scaling_factor).alias('perps_vov')
             # pl.lit('Perps.').alias('feature')
             ]
        )
    try:
        tmp = tmp.rename(columns_mapping)
        tmp = tmp.unpivot(on=tmp.collect_schema().names()[2:], index=['underlying_name', 'timestamp'],
                          variable_name='feature', value_name='value')
        tmp = tmp.sort(['underlying_name', 'feature'])
        tmp = tmp.group_by(['underlying_name', 'feature']).agg([pl.len().alias('Total'),
                                                                pl.col('value').min().alias('Min'),
                                                                pl.col('value').mean().alias('Mean'),
                                                                pl.col('value').max().alias('Max')])
        tmp = tmp.with_columns(pl.lit({'spot': 'Underlying',
                                       # 'options': 'Options',
                                       'perpetuals': 'Perps'}[eda_type]).alias('eda_type')).collect().to_pandas()
        tmp = pd.pivot(tmp, index=['eda_type', 'feature'], columns='underlying_name',
                       values=['Total', 'Min', 'Mean', 'Max']).swaplevel(axis=1, i=0, j=1)
    except pl.exceptions.ColumnNotFoundError:
        pass
    except pl.exceptions.ComputeError:
        pass
    if eda_type == 'spot':
        drawdown = drawdown.collect().to_pandas()
        drawdown = pd.pivot(drawdown, index=['eda_type', 'feature'], columns='underlying_name',
                            values=['Total', 'Min', 'Mean', 'Max']).swaplevel(axis=1, i=0, j=1)
        # tmp = pd.concat([pd.melt(tmp, ignore_index=False), pd.melt(drawdown, ignore_index=False)])
        # tmp = pd.pivot(tmp, columns=['underlying_name', np.nan], values='value')
        # tmp = tmp.swaplevel(axis=1, i=0, j=1)
        return tmp, drawdown, eda_type
    elif eda_type == 'options':
        return svix, eda_type
    return tmp
    
        
def eda_table(target_path: str, start_date: str, end_date: str, freq: str, drawdown_threshold: float) -> None:
    eda_types = ['spot', 'options', 'perpetuals']
    eda_tables = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = executor.map(lambda data_type: compute_eda_per_type(target_path, start_date, end_date, data_type,
                                                                      freq, drawdown_threshold), eda_types)
        for result in results:
            if isinstance(result, Tuple):
                if result[-1] == 'spot':
                    tmp, drawdown, _ = result
                    drawdown = drawdown.stack().reset_index([-2, -1])
                    drawdown = \
                        [drawdown.assign(underlying_name=f'{underlying_name.replace("USDT", "/USDT")}') for
                         underlying_name in SYMBOLS]
                    drawdown = pd.concat(drawdown).reset_index()
                    drawdown = pd.pivot(drawdown, index=['eda_type', 'feature'], columns=['underlying_name', 'level_2'],
                                        values='')
                    result = pd.concat([tmp, drawdown])
                elif result[-1] == 'options':
                    svix, _ = result
                    svix = [svix.assign(underlying_name=f'{underlying_name.replace("USDT", "/USDT")}') for
                            underlying_name in SYMBOLS]
                    svix = pd.concat(svix)
                    result = pd.pivot(svix, index=['eda_type', 'feature'], columns=['underlying_name', 'level_2'],
                                      values='')
            eda_tables.append(result)
    ############################################### Index ##############################################################
    underlying_idx = pd.MultiIndex.from_product([['Underlying'], ['RV', 'VoV']])
    perps_idx = pd.MultiIndex.from_product([['Perps'], ['RV', 'VoV', 'Basis']])
    options_idx = pd.MultiIndex.from_product([['Options'],
                                              [f'Crypto SVIX<sub>0<span>&#10230;</span>{d}</sub>'
                                               for d in ['1d', '1w', '1m']]+
                                              [f'VoV Crypto SVIX<sub>0<span>&#10230;</span>{d}</sub>'
                                               for d in ['1d', '1w', '1m']]])
    drawdown_idx = pd.MultiIndex.from_product([['Aggregated'], ['Drawdowns']])
    ############################################## Columns #############################################################
    columns_idx = pd.MultiIndex.from_product([['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT'],
                                              ['Total', 'Min', 'Mean', 'Max']])
    master_eda_table = \
        pd.concat([eda_table.loc[:, columns_idx] for eda_table in eda_tables if isinstance(eda_table, pd.DataFrame)])
    master_eda_table_idx = underlying_idx.append(options_idx).append(perps_idx).append(drawdown_idx)
    master_eda_table_idx = master_eda_table_idx.intersection(master_eda_table.index)
    master_eda_table = master_eda_table.loc[master_eda_table_idx, :]
    master_eda_table.index.names = ['', '']
    master_eda_table.columns.names = ['', '']

    # def eda_to_latex(master_eda_table: pd.DataFrame) -> str:
    #     markets = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT']
    #     market_features = {'Underlying': ['RV', 'VoV'], 'Perps': ['RV', 'VoV', 'Basis']}
    #     latex = StringIO()
    #     latex.write(r'\begin{table}[H]' + '\n')
    #     latex.write(r'\centering' + '\n')
    #     latex.write(r'\normalsize' + '\n')
    #     latex.write(r'\begin{tabular}{lllrrrr}' + '\n')
    #     latex.write(r'\toprule' + '\n')
    #     latex.write(r'Crypto Pair & Market & Feature & Total & Min & Mean & Max \\' + '\n')
    #     latex.write(r'\midrule' + '\n')
    #     for market_idx, market in enumerate(markets):
    #         latex.write(rf'\multirow{{5}}{{*}}{{{market}}}' + '\n')
    #         row_idx = 0
    #         for market_type, features in market_features.items():
    #             for feature_idx, feature in enumerate(features):
    #                 try:
    #                     row = master_eda_table.loc[(market_type, feature), market]
    #                     total = row['Total']
    #                     minimum = row['Min']
    #                     mean = row['Mean']
    #                     maximum = row['Max']
    #                     values = (f'{total:,.2f}', f'{minimum: .2f}', f'{mean: .2f}', f'{maximum: .2f}')
    #                     # Underlying
    #                     if row_idx == 0:
    #                         latex.write(rf'& \multirow{{2}}{{*}}{{{market_type}}}'
    #                                     rf' & {feature}'
    #                                     rf' & {values[0]} & {values[1]} & '
    #                                     rf'{values[2]} & {values[3]} \\' + '\n')
    #                     elif row_idx == 1:
    #                         latex.write(rf'& & {feature}'
    #                                     rf' & {values[0]} & {values[1]} & '
    #                                     rf'{values[2]} & {values[3]} \\' + '\n')
    #                         latex.write(r'\cline{2-7}' + '\n')
    #                     # Perps.
    #                     elif row_idx == 2:
    #                         latex.write(rf'& \multirow{{3}}{{*}}{{{market_type}}}'
    #                                     rf' & {feature}'
    #                                     rf' & {values[0]} & {values[1]} & '
    #                                     rf'{values[2]} & {values[3]} \\' + '\n')
    #
    #                     # Remaining Perps. rows
    #                     else:
    #                         latex.write(rf'& & {feature}'
    #                                     rf' & {values[0]} & {values[1]} & '
    #                                     rf'{values[2]} & {values[3]} \\' + '\n')
    #                     row_idx += 1
    #                 except KeyError:
    #                     continue
    #         latex.write(r'\midrule' + '\n')
    #     # Aggregated Options
    #     aggregated_options_idx = master_eda_table.index.get_level_values(0) == 'Options'
    #     rows = master_eda_table.loc[aggregated_options_idx, "BTC/USDT"]
    #
    #     # def from_html_latex(feature: str) -> str:
    #     #     match = re.search(r'(?P<prefix>.*?SVIX)<sub>0<span>&#10230;</span>(?P<maturity>[^<]+)</sub>', feature)
    #     #     if match:
    #     #         prefix = match.group('prefix')
    #     #         maturity = match.group('maturity')
    #     #         pdb.set_trace()
    #     #         return rf"$\text{{{prefix}}}_{{0\rightarrow {maturity}}}$"
    #     #     return feature
    #     def from_html_latex(feature: str) -> str:
    #         match = re.search(r'(?P<prefix>.*?SVIX)<sub>0<span>&#10230;</span>(?P<maturity>[^<]+)</sub>', feature)
    #         if match:
    #             prefix = match.group('prefix').replace('Crypto SVIX', 'CSVIX')
    #             maturity = match.group('maturity')
    #             return rf"$\text{{{prefix}}}_{{0\rightarrow {maturity}}}$"
    #
    #     # Aggregated Options
    #     aggregated_options_idx = master_eda_table.index.get_level_values(0) == 'Options'
    #     rows = master_eda_table.loc[aggregated_options_idx, 'BTC/USDT']
    #     for idx, feature in enumerate(rows.index.get_level_values(1)):
    #         row = rows.loc[rows.index.get_level_values(1) == feature, :].iloc[0]
    #         if idx == 0:
    #             latex.write(
    #                 rf'\multirow{{6}}{{*}}{{}}'
    #                 rf' & \multirow{{6}}{{*}}{{Options}}'
    #                 rf' & {from_html_latex(feature)}'
    #                 rf' & {row["Total"]:,.0f}'
    #                 rf' & {row["Min"]:.2f}'
    #                 rf' & {row["Mean"]:.2f}'
    #                 rf' & {row["Max"]:.2f} \\'
    #                 '\n'
    #             )
    #         else:
    #             latex.write(
    #                 rf' & '
    #                 rf' & {from_html_latex(feature)}'
    #                 rf' & {row["Total"]:,.0f}'
    #                 rf' & {row["Min"]:.2f}'
    #                 rf' & {row["Mean"]:.2f}'
    #                 rf' & {row["Max"]:.2f} \\'
    #                 '\n'
    #             )
    #     # Aggregated Drawdowns
    #     row = master_eda_table.loc[('Aggregated', 'Drawdowns'), 'BTC/USDT']
    #     total = row['Total']
    #     minimum = row['Min']
    #     mean = row['Mean']
    #     maximum = row['Max']
    #     latex.write(r'\multirow{1}{*}{}'
    #                 r' & Aggregated & Drawdowns'
    #                 rf' & {total:,.2f}'
    #                 rf' & {minimum: .2f}'
    #                 rf' & {mean: .2f}'
    #                 rf' & {maximum: .2f} \\'+ '\n')
    #     latex.write(r'\bottomrule' + '\n')
    #     latex.write(r'\end{tabular}' + '\n')
    #     latex.write(r'\end{table}' + '\n')
    #     return latex.getvalue()
    def eda_to_latex(master_eda_table: pd.DataFrame) -> str:
        markets = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT']
        market_features = {'Underlying': ['RV', 'VoV'], 'Perps': ['RV', 'VoV', 'Basis']}
        underlying_block_height = (master_eda_table.index.get_level_values(0) == 'Underlying').sum()
        perps_block_height = (master_eda_table.index.get_level_values(0) == 'Pers').sum()
        market_block_height = underlying_block_height + perps_block_height
        latex = StringIO()
        latex.write(r'\begin{table}[H]' + '\n')
        latex.write(r'\centering' + '\n')
        latex.write(r'\normalsize' + '\n')
        latex.write(r'\begin{tabular}{lllrrrr}' + '\n')
        latex.write(r'\toprule' + '\n')
        latex.write(r'Crypto Pair & Market & Feature & Total & Min & Mean & Max \\'+ '\n')
        latex.write(r'\midrule' + '\n')
        for market_idx, market in enumerate(markets):
            row_idx = 0
            for market_type, features in market_features.items():
                for feature in features:
                    try:
                        row = master_eda_table.loc[(market_type, feature), market]
                        total = row['Total']
                        minimum = row['Min']
                        mean = row['Mean']
                        maximum = row['Max']
                        values = (
                            f'{total:,.2f}',
                            f'{minimum:.2f}',
                            f'{mean:.2f}',
                            f'{maximum:.2f}'
                        )
                    except KeyError:
                        continue
                    # First row of the market
                    if row_idx == 0:
                        latex.write(
                            rf'\multirow{{{market_block_height}}}{{*}}{{{market}}}'
                            rf' & \multirow{{2}}{{*}}{{{market_type}}}'
                            rf' & {feature}'
                            rf' & {values[0]}'
                            rf' & {values[1]}'
                            rf' & {values[2]}'
                            rf' & {values[3]} \\'
                            '\n'
                        )
                    # Second Underlying row
                    elif row_idx == 1:
                        latex.write(
                            rf'& & {feature}'
                            rf' & {values[0]}'
                            rf' & {values[1]}'
                            rf' & {values[2]}'
                            rf' & {values[3]} \\'
                            '\n'
                        )
                        latex.write(r'\cline{2-7}' + '\n')
                    # First Perps row
                    elif row_idx == 2:
                        latex.write(
                            rf'& \multirow{{3}}{{*}}{{{market_type}}}'
                            rf' & {feature}'
                            rf' & {values[0]}'
                            rf' & {values[1]}'
                            rf' & {values[2]}'
                            rf' & {values[3]} \\'
                            '\n'
                        )
                    # Remaining Perps rows
                    else:
                        latex.write(
                            rf'& & {feature}'
                            rf' & {values[0]}'
                            rf' & {values[1]}'
                            rf' & {values[2]}'
                            rf' & {values[3]} \\'
                            '\n'
                        )
                    row_idx += 1
            # Separate markets
            if market_idx < len(markets) - 1:
                latex.write(r'\midrule' + '\n')
        # Aggregated Options
        def from_html_latex(feature: str) -> str:
            match = re.search(r'(?P<prefix>.*?SVIX)<sub>0<span>&#10230;</span>(?P<maturity>[^<]+)</sub>', feature)
            if match:
                prefix = match.group('prefix').replace('Crypto SVIX', 'cSVIX')
                maturity = match.group('maturity')
                return rf'$\text{{{prefix}}}_{{0\rightarrow {maturity}}}$'
            return feature
        aggregated_options_idx = master_eda_table.index.get_level_values(0) == 'Options'
        rows = master_eda_table.loc[aggregated_options_idx, 'BTC/USDT']
        features = rows.index.get_level_values(1)
        for idx, feature in enumerate(features):
            row = rows.loc[rows.index.get_level_values(1) == feature, :].iloc[0]
            if idx == 0:
                latex.write(
                    rf'& \multirow{{6}}{{*}}{{Options}}'
                    rf' & {from_html_latex(feature)}'
                    rf' & {row["Total"]:,.0f}'
                    rf' & {row["Min"]:.2f}'
                    rf' & {row["Mean"]:.2f}'
                    rf' & {row["Max"]:.2f} \\'
                    '\n'
                )
            else:
                latex.write(
                    rf'& & {from_html_latex(feature)}'
                    rf' & {row["Total"]:,.0f}'
                    rf' & {row["Min"]:.2f}'
                    rf' & {row["Mean"]:.2f}'
                    rf' & {row["Max"]:.2f} \\'
                    '\n'
                )
        latex.write(r'\midrule' + '\n')
        # Aggregated Drawdowns
        row = master_eda_table.loc[
            ('Aggregated', 'Drawdowns'),
            'BTC/USDT'
        ]
        latex.write(
            r'& Aggregated & Drawdowns'
            rf' & {row["Total"]:,.2f}'
            rf' & {row["Min"]:.2f}'
            rf' & {row["Mean"]:.2f}'
            rf' & {row["Max"]:.2f} \\'
            '\n'
        )
        latex.write(r'\bottomrule' + '\n')
        latex.write(r'\end{tabular}' + '\n')
        latex.write(r'\end{table}' + '\n')
        return latex.getvalue()
    print(eda_to_latex(master_eda_table))
    pdb.set_trace()


def plot_transfer_entropy_network(te_matrix, top_k_edges_per_node: int = 3, show_legend: bool = True):
    labels = te_matrix.index.tolist()
    G = nx.DiGraph()
    for node in labels:
        G.add_node(node)
    for source in labels:
        for target in labels:
            if source != target:
                te = te_matrix.loc[source, target]
                if np.isfinite(te) and te > 0:
                    G.add_edge(source, target, weight=te)
    G_sparse = nx.DiGraph()
    G_sparse.add_nodes_from(G.nodes())
    for node in G.nodes():
        strongest = sorted(G.out_edges(node, data='weight'), key=lambda e: -e[2])[:top_k_edges_per_node]
        for u, v, w in strongest:
            G_sparse.add_edge(u, v, weight=w)
    G = G_sparse
    slash_symbols = [s.replace('USDT', '/USDT') for s in SYMBOLS]
    def symbol_of(lbl):
        return next((s for s in slash_symbols if lbl.startswith(s)), lbl)
    ordered_labels = sorted(labels, key=lambda l: (symbol_of(l), l))
    pos = nx.circular_layout(ordered_labels)

    symbols_in_order = list(dict.fromkeys(symbol_of(l) for l in ordered_labels))
    palette = px.colors.qualitative.Plotly
    color_by_symbol = {s: palette[i % len(palette)] for i, s in enumerate(symbols_in_order)}
    edge_traces = []
    arrow_annotations = []
    max_te = max([G[u][v]['weight'] for u, v in G.edges()], default=1.0)

    def bezier_curve(x0, y0, x1, y1, control_offset_x, control_offset_y, n=40):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = mx + control_offset_x, my + control_offset_y
        t = np.linspace(0, 1, n)
        xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
        ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
        return xs, ys

    for source, target in G.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        te = G[source][target]['weight']
        is_bidirectional = G.has_edge(target, source)
        dx, dy = x1 - x0, y1 - y0
        if is_bidirectional:
            u, v = sorted([source, target])
            ux, uy = pos[u]
            vx, vy = pos[v]
            dx_c, dy_c = vx - ux, vy - uy
            length_c = (dx_c ** 2 + dy_c ** 2) ** 0.5
            perp_x, perp_y = -dy_c / length_c, dx_c / length_c
            sign = 1 if (source, target) == (u, v) else -1
            control_offset_x = sign * 0.15 * length_c * perp_x
            control_offset_y = sign * 0.15 * length_c * perp_y
        else:
            control_offset_x = control_offset_y = 0.0
        xs, ys = bezier_curve(x0, y0, x1, y1, control_offset_x, control_offset_y)
        edge_traces.append(go.Scatter(x=xs, y=ys, mode='lines',
                                      line=dict(width=1 + 4 * te / max_te, color='rgba(0,0,0,0.45)'),
                                      hoverinfo='text', text=f'{source} \u2192 {target}<br>TE = {te:.4f}',
                                      showlegend=False))
        tail_idx, head_idx = -6, -3
        arrow_annotations.append(dict(x=xs[head_idx], y=ys[head_idx], ax=xs[tail_idx], ay=ys[tail_idx],
                                      xref='x', yref='y', axref='x', ayref='y',
                                      showarrow=True, arrowhead=2, arrowsize=1.0,
                                      arrowwidth=1 + 2 * te / max_te, arrowcolor='rgba(0,0,0,0.6)'))
    node_trace_list = []
    for sym in symbols_in_order:
        sym_labels = [n for n in labels if symbol_of(n) == sym]
        node_trace_list.append(go.Scatter(
            x=[pos[n][0] for n in sym_labels], y=[pos[n][1] for n in sym_labels],
            mode='markers', hoverinfo='text', text=sym_labels, textfont=dict(size=3 * LABEL_AXIS_FONT_SIZE),
            name=sym, legendgroup=sym, showlegend=show_legend,
            marker=dict(size=LABEL_AXIS_FONT_SIZE, line=dict(width=1, color='black'), color=color_by_symbol[sym]),
        ))
    label_x, label_y, label_text = [], [], []
    for n in labels:
        x, y = pos[n]
        offset = 1.18
        label_x.append(x * offset)
        label_y.append(y * offset)
        feature_only = n[len(symbol_of(n)):].strip()
        label_text.append(feature_only)
    label_trace = go.Scatter(x=label_x, y=label_y, mode='text', text=label_text,
                             textfont=dict(size=max(8, LABEL_AXIS_FONT_SIZE * 0.5)),
                             textposition='middle center', hoverinfo='skip', showlegend=False)
    fig = go.Figure()
    for trace in edge_traces:
        fig.add_trace(trace)
    for trace in node_trace_list:
        fig.add_trace(trace)
    fig.add_trace(label_trace)
    fig.update_layout(title=dict(text='Transfer Entropy Network', x=0.5, xanchor='center'),
                      xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showline=False,
                                 range=[-1.5, 1.5]),
                      yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, showline=False,
                                 scaleanchor='x', scaleratio=1, range=[-1.5, 1.5]),
                      annotations=arrow_annotations,
                      plot_bgcolor='white', paper_bgcolor='white', width=900, height=700,
                      margin=dict(l=40, r=40, t=80, b=40))
    return fig, arrow_annotations


def add_subfig_annotations(parent_fig, sub_annotations, row, col):
    subplot_ref = parent_fig.get_subplot(row=row, col=col)
    x_ref = subplot_ref.xaxis.plotly_name.replace('axis', '')  # 'xaxis2' -> 'x2'
    y_ref = subplot_ref.yaxis.plotly_name.replace('axis', '')
    for ann in sub_annotations:
        ann_clean = {k: v for k, v in ann.items() if k not in ('xref', 'yref', 'axref', 'ayref')}
        parent_fig.add_annotation(**ann_clean, xref=x_ref, yref=y_ref, axref=x_ref, ayref=y_ref)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script handling the modelling and the training of our '
                                                 'market simulator and our RL agent.')
    parser.add_argument('--target_path', type=str, help='Target directory to read data from.', default='./data_centre')
    parser.add_argument('--crash_date', help='Crash date to use to display network visually', default='2023-01-01',
                        type=str)
    parser.add_argument('--non_crash_date', help='Non crash date to use to display network visually',
                        default='2023-01-02', type=str)
    parser.add_argument('--start_date', help='Start date', default='2023-01-01', type=str)
    parser.add_argument('--end_date', help='End date', default='2023-01-08', type=str)
    parser.add_argument('--freq', help='Granularity to use for EDA', default='1h', type=str)
    parser.add_argument('--eda_type', help='Type of EDA to generate', default='table', type=str)
    parser.add_argument('--te_lags', help='Number of lags to use for computing TE', default=6, type=int)
    parser.add_argument('--drawdown_threshold', help='Threshold to use to determine a drawdown', default=.33,
                        type=float)
    args = args = parser.parse_args()
    if args.eda_type == 'table':
        eda_table(args.target_path, args.start_date, args.end_date, args.freq, args.drawdown_threshold)
    elif args.eda_type == 'visuals':
        svix_cols = {'rv': ['svix_1d', 'svix_30d', 'svix_7d'], 'vov': ['svix_1d_vov', 'svix_30d_vov', 'svix_7d_vov']}
        data_reader_obj = DataReader(target_path=args.target_path, start_date='2023-01-01', end_date='2023-01-08',
                                     freq=args.freq, drawdown_threshold=args.drawdown_threshold)
        figure_title = {'rv': 'Realised Volatility', 'vov': 'Volatility-of-Volatility'}
        for col, uncertainty_type in enumerate(['rv', 'vov']):
            fig = make_subplots(rows=3, cols=4, specs=[[{'colspan': 2}, None, {'colspan': 2}, None],
                                                       [{'colspan': 2}, None, {'colspan': 2}, None],
                                                       [{'colspan': 4, 'secondary_y': True}, None, None, None]],
                                vertical_spacing=0.15, horizontal_spacing=0.04)
            data_reader_obj.uncertainty_type = uncertainty_type
            network_table = \
                data_reader_obj.network_table.collect().to_pandas().set_index(['underlying_name', 'timestamp'])
            network_table = \
                network_table.stack().reset_index([0, -1]).rename(columns={'level_2': 'features', 0: 'values'})
            network_table = pd.pivot(network_table, columns=['underlying_name', 'features'], values='values')
            market_features = \
                network_table.loc[:, network_table.columns.get_level_values(1).isin(svix_cols[uncertainty_type])]
            market_features = market_features.T.groupby(level=1).last().T
            market_features.columns = pd.MultiIndex.from_product([[''], svix_cols[uncertainty_type]])
            network_table = network_table.drop(level=1, columns= svix_cols[uncertainty_type])
            network_table = pd.concat([market_features, network_table], axis=1)
            network_table = network_table.ffill().bfill()
            ############################################################################################################
            # Spectral Radius Visualisation
            ############################################################################################################
            network_tensor = \
                torch.from_numpy(
                    network_table.values.reshape((network_table.shape[0] // data_reader_obj.intraday_periods,
                                                  data_reader_obj.intraday_periods, network_table.shape[1])))
            network_tensor_centered = network_tensor - network_tensor.mean(dim=1, keepdim=True)
            std = torch.clamp(network_tensor.std(dim=1, keepdim=True, unbiased=True), min=1e-8)
            network_tensor_standardized = network_tensor_centered / std
            covariance = (network_tensor_centered.transpose(1, 2) @ network_tensor_centered / (
                        network_tensor_centered.shape[1] - 1))
            covariance_spectral_radius = torch.linalg.eigvalsh(covariance)[:, -1]
            covariance_spectral_radius = pd.Series(data=covariance_spectral_radius.detach().cpu().numpy(),
                                                   index=network_table.index.normalize().unique()).resample('7D').last()
            correlation = (network_tensor_standardized.transpose(1, 2) @ network_tensor_standardized / (
                        network_tensor_standardized.shape[1] - 1))
            correlation_spectral_radius = torch.linalg.eigvalsh(correlation)[:, -1]
            correlation_spectral_radius = \
                pd.Series(data=correlation_spectral_radius.detach().cpu().numpy(),
                          index=network_table.index.normalize().unique()).resample('7D').last()
            fig.add_trace(go.Scatter(x=covariance_spectral_radius.index.to_pydatetime(),
                                     y=covariance_spectral_radius.values, name='Covariance<br>Spectral<br>Radius',
                                     mode='lines',
                                     line=dict(width=5), legend='legend2', showlegend=True), row=3, col=1,
                          secondary_y=False)
            fig.add_trace(go.Scatter(x=correlation_spectral_radius.index.to_pydatetime(),
                                     y=correlation_spectral_radius.values, name='Correlation<br>Spectral<br>Radius',
                                     mode='lines', line=dict(width=5), legend='legend3', showlegend=True), row=3, col=1,
                          secondary_y=True)
            fig.update_yaxes(title_text='Covariance Spectral Radius', row=3, col=1, secondary_y=False,
                             title_font=dict(size=LABEL_AXIS_FONT_SIZE))
            fig.update_yaxes(title_text='Correlation Spectral Radius', row=3, col=1, secondary_y=True,
                             title_font=dict(size=LABEL_AXIS_FONT_SIZE))
            fig.update_xaxes(tickangle=45, showline=True, linewidth=1.5, linecolor='black', mirror=False,
                             showgrid=False, tickfont=dict(size=2 * LABEL_AXIS_FONT_SIZE), zeroline=False, row=3, col=1)
            fig.update_yaxes(showline=True, linewidth=1.5, linecolor='black', mirror=False, showgrid=False,
                             showticklabels=True, row=3, col=1)
            fig.update_layout(legend2=dict(x=1.01, y=0.14, xanchor='left', yanchor='bottom', orientation='v',
                                           font=dict(size=LABEL_AXIS_FONT_SIZE)),
                              legend3=dict(x=1.01, y=0.08, xanchor='left', yanchor='bottom', orientation='v',
                                           font=dict(size=LABEL_AXIS_FONT_SIZE)))
            weekly_drawdown = data_reader_obj.drawdown.resample('7D').last()
            weekly_drawdown.index = weekly_drawdown.index.to_pydatetime()
            weekly_drawdown = weekly_drawdown['drawdown_dummy']
            starts = weekly_drawdown.index[(weekly_drawdown == 1) & (weekly_drawdown.shift(1, fill_value=0) == 0)]
            ends = weekly_drawdown.index[(weekly_drawdown == 1) & (weekly_drawdown.shift(-1, fill_value=0) == 0)]
            for start, end in zip(starts, ends):
                fig.add_vrect(x0=pd.Timestamp(start).to_pydatetime(),
                              x1=(pd.Timestamp(end) + pd.Timedelta(days=1)).to_pydatetime(),
                              fillcolor='green', opacity=0.15, line_width=0, layer='below', row=2, col=1)
            ############################################################################################################
            # Transfer Entropy Network and Partial Correlation Heatmap
            ############################################################################################################
            for row, date in enumerate([args.crash_date, args.non_crash_date]):
                tmp_network_table = network_table.loc[network_table.index.normalize() == date, :]
                transfer_entropy_table = transfer_entropy_matrix(tmp_network_table, lag=args.te_lags)
                pdb.set_trace()
                labels = transfer_entropy_table.index.tolist()
                labels = ['/USDT<br>'.join(label.split("USDT_")) for label in labels]
                labels = \
                    list(map(lambda x: x.split('<br>')[0] + ' ' + FEATURE_NAME_MAPPING[x.split('<br>')[-1]]
                             if 'svix' not in x else FEATURE_NAME_MAPPING[x], labels))
                transfer_entropy_table.index = labels
                transfer_entropy_table.columns = labels
                tmp_network_centered = tmp_network_table - tmp_network_table.mean()
                std = tmp_network_table.std().clip(lower=1e-8)
                tmp_network_standardized = tmp_network_centered / std
                covariance = \
                    (tmp_network_centered.transpose() @ tmp_network_centered / (tmp_network_centered.shape[1] - 1))
                covariance_spectral_radius = np.linalg.eigvalsh(covariance)
                correlation = (tmp_network_standardized.transpose() @ tmp_network_standardized / (
                            tmp_network_standardized.shape[1] - 1))
                correlation_spectral_radius = np.linalg.eigvalsh(correlation)
                precision_matrix = np.linalg.pinv(correlation, hermitian=True)
                partial_corr = \
                    (-precision_matrix / np.sqrt(np.outer(np.diag(precision_matrix), np.diag(precision_matrix))))
                np.fill_diagonal(partial_corr, 0.0)
                fig.add_trace(go.Heatmap(z=partial_corr, x=labels, y=labels,
                                         colorscale=[[0.0, 'rgb(49,54,149)'], [0.25, 'rgb(116,173,209)'],
                                                     [0.5, 'rgb(255,255,255)'], [0.75, 'rgb(244,109,67)'],
                                                     [1.0, 'rgb(165,0,38)']],
                                         zmin=-1, zmax=1, zmid=0, xgap=.4, ygap=.4,
                                         colorbar=dict(title='Partial<br>Correlation', thickness=12, len=0.6, y=.7,
                                                       yanchor='middle', x=1.02,
                                                       title_font=dict(size=1.5 * LABEL_AXIS_FONT_SIZE),
                                                       tickfont=dict(size=LABEL_AXIS_FONT_SIZE)),
                                         showscale=True if row == 0 else False),
                              row=row+1, col=3)
                fig.update_yaxes(showline=False, linewidth=1.5, linecolor='black', mirror=False, showgrid=False,
                                 showticklabels=False, row=row+1, col=3)
                fig.update_xaxes(showline=False, linewidth=1.5, linecolor='black', mirror=False, showgrid=False,
                                 showticklabels=True if row > 0 else False, row=row+1, col=3,
                                 ticklabelstandoff=6)
                te_fig, annotations = plot_transfer_entropy_network(te_matrix=transfer_entropy_table,
                                                                    show_legend=True if row== 0 else False,
                                                                    top_k_edges_per_node=2)
                for trace in te_fig.data:
                    fig.add_trace(trace, row=row+1, col=1)
                fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, showline=False, row=row+1, col=1)
                fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, showline=False, row=row+1, col=1)
                #, scaleanchor='x3',scaleratio=1,
                add_subfig_annotations(fig, annotations, row=row + 1, col=1)
                fig.update_layout(title=dict(text=(
                    f'Network Structure and Spectral-Radius Visualisation of {figure_title[uncertainty_type]}'),
                    x=0.5, xanchor='center', y=0.98, yanchor='top', font=dict(size=TITLE_FONT_SIZE)),
                    width=2 * WIDTH, height=3 * HEIGHT, margin=dict(t=220, b=80, l=90, r=120),
                    paper_bgcolor='white', plot_bgcolor='white', font=dict(size=LABEL_AXIS_FONT_SIZE))
            subplot_2_1 = fig.get_subplot(row=2, col=1)
            x_domain = subplot_2_1.xaxis.domain
            y_domain = subplot_2_1.yaxis.domain
            legend_x_center = (x_domain[0] + x_domain[1]) / 2
            legend_y_below = y_domain[0] - 0.04
            fig.update_layout(legend=dict(orientation='h', x=legend_x_center, y=legend_y_below,
                                          xanchor='center', yanchor='top', title=dict(text='')))
            fig.write_image(f'./figures/{uncertainty_type}_eda.pdf', format='pdf')
    else:
        raise TypeError('EDA type is not recognised. Run this script with a known type.')



