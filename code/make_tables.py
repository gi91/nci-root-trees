"""Fill the LaTeX table templates from experiment outputs and check displayed values."""

import argparse
import csv
from pathlib import Path
import re

import pandas as pd
from scipy.stats import norm


TABLE = re.compile(r'\\begin\{table\}.*?\\end\{table\}', re.S)
END_ROW = chr(92) * 2
METHODS = ('CART', 'Marginal', 'NCI', 'NCI-D', 'Filtered', 'Filtered-D', 'Balanced NCI')
SHORT_METHODS = ('CART', 'Marginal', 'NCI', 'Filtered')
FIXED_SAMPLE = {'1985--2026': 'main', 'Earlier sample': 'historical'}
EXPERIMENTS = {'Exact': ('exact', 1.), 'Near': ('near', .99), 'Noisier': ('near', .95)}
TARGET = {'Inflation': 'CPIAUCSL', r'Ind.\ production': 'INDPRO'}
CUTOFFS_AND_SEEDS = ((.90, 20261207), (.95, 20261207), (.98, 20261207), (.95, 20261217), (.95, 20261227))


def indexed(results, filename, fields):
    return pd.read_csv(results / filename).set_index(fields).sort_index()


def controlled(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    n, serial, name = cells[:3]
    kind = {'Original': 'base', 'Exact': 'exact', 'Near': 'near'}[name]
    return {i: f'{data.loc[(int(n), float(serial), kind, 0 if kind == "base" else 10, method), "strong_block"]:.3f}'
            for i, method in enumerate(METHODS, 3)}


def unperturbed(cells, data, fallback):
    if cells[0] not in FIXED_SAMPLE:
        return {}
    key = FIXED_SAMPLE[cells[0]], int(cells[1])
    methods = (*SHORT_METHODS, 'Balanced NCI')
    values = {2: str(int(data.loc[(*key, 'CART'), 'targets']))}
    for i, method in enumerate(methods):
        entry = data.loc[(*key, method)]
        values[i + 3] = f'{entry.median_switch:.3f}'
        values[i + 8] = f'{entry.median_stump_rel:.3f}'
    values[13] = f'{100 * fallback.loc[key, "fallback_share"]:.2f}'
    return values


def duplicates(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    n, source, name = cells[:3]
    kind, rho = EXPERIMENTS[name]
    key = int(n), source, kind, 10, rho
    values = {i: f'{100 * data.loc[(*key, method), "group_change"]:.2f}' for i, method in enumerate(METHODS, 3)}
    for i, method in enumerate(('NCI', 'Balanced NCI'), 10):
        values[i] = f'{data.loc[(*key, method), "median_mse_over_own_base"]:.3f}'
    return values


def clusters(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    row = data.loc[(int(cells[0]), cells[1], float(cells[2]))]
    fields = ['all_with_source', 'copy_share', 'partition_changes', 'both_conditions']
    values = {3: f'{row.source_copy_rho:.3f}', 4: f'{row.copy_copy_rho:.3f}'}
    values.update({i: f'{100 * row[field]:.1f}' for i, field in enumerate(fields, 5)})
    return values


def sensitivity(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    key = int(cells[0]), cells[1]
    return {i: f'{100 * data.loc[(*key, *config), "difference"]:+.2f}'
            for i, config in enumerate(CUTOFFS_AND_SEEDS, 2)}


def complementary(cells, data):
    sets = {'p_2': 'blocks', 'a': 'isolated', r'\lambda': 'nonlinear'}
    match = re.fullmatch(r'\$(p_2|a|\\lambda)=([\d.]+)\$', cells[0])
    if not match:
        return {}
    variable, value = match.groups()
    design = sets[variable]
    key = design, float(value), int(cells[1])
    values = {}
    if design != 'nonlinear':
        values.update({i: f'{data.loc[(*key, method), "correct_root_share"]:.2f}' for i, method in enumerate(SHORT_METHODS, 2)})
    values.update({i: f'{data.loc[(*key, method), "mean_paired_mse_over_cart"]:.3f}' for i, method in enumerate(SHORT_METHODS[1:], 7)})
    return values


def full_trees(cells, data, realtime):
    if cells[0] not in TARGET:
        return {}
    key = TARGET[cells[0]], int(cells[1])
    values = {i: f'{data.loc[(*key, method, "final", "tree"), "root_switch_rate"]:.3f}'
              for i, method in enumerate(SHORT_METHODS, 2)}
    if realtime:
        for i, method in enumerate(SHORT_METHODS, 6):
            final = data.loc[(*key, method, 'final', 'tree'), 'msfe_over_ar']
            first = data.loc[(*key, method, 'first', 'tree'), 'msfe_over_ar']
            values[i] = f'{final:.2f} / {first:.2f}'
        return values
    if key[1] in (60, 120):
        values.update({i: f'{data.loc[(*key, method, "final", "tree"), "bootstrap_agreement"]:.2f}'
                       for i, method in enumerate(SHORT_METHODS, 6)})
    selections = [('Marginal', 'tree'), ('NCI', 'tree'), ('Filtered', 'tree'),
                  ('Marginal', 'univariate'), ('Filtered', 'univariate'), ('Marginal', 'lasso')]
    for i, (method, model) in enumerate(selections, 10):
        stats = data.loc[(*key, method, 'final', model)]
        star = '$^*$' if stats.dm_pvalue < 2 * norm.sf(1.96) else ''
        values[i] = f'{stats.msfe_over_ar:.2f}{star}'
    return values


def margin(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    row = data.loc[(int(cells[0]), cells[1], .99)]
    return {2: f'{int(row.fits_with_structure)}/{int(row.fits)}', 3: f'{int(row.forecasts_with_structure):,}',
            4: f'{int(row.certified_forecasts):,}', 5: f'{100 * row.certified_given_structure:.2f}',
            6: f'{100 * row.certified_share_all:.2f}'}


def natural_pairs(cells, data):
    if cells[0] not in ('60', '120'):
        return {}
    block = data[(data.window == int(cells[0])) & (data.removed == cells[1])].set_index('method')
    methods = ('Marginal', 'NCI-D', 'Balanced NCI')
    values = {2: f'{block.median_train_abs_rho.iloc[0]:.3f}'}
    values.update({i: f'{100 * block.loc[m, "group_switch_share"]:.2f}' for i, m in enumerate(methods, 3)})
    values.update({i: f'{block.loc[m, "median_mse_one_over_both"]:.4f}' for i, m in enumerate(methods, 6)})
    return values


def render(template, name, fill, verification):
    rendered = []
    for line in template.splitlines():
        if line.endswith(END_ROW) and ' & ' in line:
            cells = [cell.strip() for cell in line[:-2].split('&')]
            for i, value in fill(cells).items():
                key_columns = 3 if name in {'sim-copies', 'fred-duplicates', 'clusters'} else 2
                verification.append((name, ' / '.join(cells[:key_columns]), i + 1, cells[i], value, cells[i] == value))
                cells[i] = value
            line = ' & '.join(cells) + ' ' + END_ROW
        rendered.append(line)
    return '\n'.join(rendered) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--appendix-results', type=Path, help='Also render the appendix tables (complementary simulations, full trees, real time)')
    parser.add_argument('--template', type=Path, default=Path(__file__).resolve().parents[1] / 'reference/table_templates.tex')
    args = parser.parse_args()
    def read(name, key):
        return indexed(args.results, name, key)

    sim = read('redundancy_simulation_summary.csv', ['window', 'serial', 'kind', 'copies', 'method'])
    stump = read('stump_summary.csv', ['sample', 'window', 'method'])
    fallback = read('stump_fallback.csv', ['sample', 'window'])
    dup = read('redundancy_summary.csv', ['window', 'source', 'kind', 'copies', 'nominal_rho', 'method'])
    diagnostics = read('cluster_diagnostics.csv', ['window', 'source', 'nominal_rho'])
    sensitivity_data = read('cluster_sensitivity.csv', ['window', 'source', 'cutoff', 'seed'])
    renderers = {'sim-copies': lambda cells: controlled(cells, sim),
                 'stumps': lambda cells: unperturbed(cells, stump, fallback),
                 'fred-duplicates': lambda cells: duplicates(cells, dup),
                 'clusters': lambda cells: clusters(cells, diagnostics),
                 'cluster-sensitivity': lambda cells: sensitivity(cells, sensitivity_data)}
    if (args.results / 'margin_summary.csv').exists():
        margins = read('margin_summary.csv', ['window', 'source', 'nominal_rho'])
        pairs = pd.read_csv(args.results / 'natural_pairs_summary.csv')
        renderers.update({'cluster-margin': lambda cells: margin(cells, margins),
                          'fred-natural-pairs': lambda cells: natural_pairs(cells, pairs)})
    if args.appendix_results:
        extra = indexed(args.appendix_results, 'appendix_simulations.csv', ['design', 'parameter', 'n', 'method'])
        dimensions = ['target', 'window', 'method', 'evaluation', 'model']
        fixed = indexed(args.appendix_results, 'appendix_trees_fixed_summary.csv', dimensions)
        realtime = indexed(args.appendix_results, 'appendix_trees_realtime_summary.csv', dimensions)
        renderers.update({'sim': lambda cells: complementary(cells, extra),
                          'headline': lambda cells: full_trees(cells, fixed, False),
                          'realtime': lambda cells: full_trees(cells, realtime, True)})
    args.output.mkdir(parents=True, exist_ok=True)
    verification = []
    for table in TABLE.findall(args.template.read_text()):
        name = re.search(r'\\label\{tab:([^}]+)\}', table).group(1)
        if name in renderers:
            filename = f'{name}.tex'
            (args.output / filename).write_text(render(table, name, renderers[name], verification))
    with (args.output / 'manuscript_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['table', 'row', 'column', 'manuscript', 'computed', 'matches'])
        writer.writerows(verification)
    comparison = pd.DataFrame(verification, columns=['table', 'row', 'column', 'manuscript', 'computed', 'matches'])
    print(comparison.groupby('table').matches.agg(['sum', 'count']).to_string())


if __name__ == '__main__':
    main()
