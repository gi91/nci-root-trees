"""Regenerate the tables and figures of the manuscript; --appendix also runs the appendix exercises."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / 'data/fred-md'


def verify_release_files():
    with (DATA / 'sources_2026.csv').open(newline='') as manifest:
        for entry in csv.DictReader(manifest):
            path = DATA / '2026' / entry['file']
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry['sha256']:
                raise ValueError(f'Checksum mismatch for {path.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PACKAGE / 'regenerated')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--appendix', '--appendix-reconstructions', dest='appendix', action='store_true',
                        help='also run the complementary simulations and the full-tree exercises (Tables 6-8)')
    parser.add_argument('--skip-theory-figure', action='store_true', help='skip Figure 1 (about 5 minutes for the p = 80 delta-method points)')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    verify_release_files()
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')

    def run(script, *arguments):
        print(f'Running {script}', flush=True)
        subprocess.run([sys.executable, str(PACKAGE / 'code' / script), *map(str, arguments)], env=env, check=True)

    november = DATA / '2026/2026-11-md.csv'
    run('plot_theory.py', output / 'fig_theoryMGZ.pdf')
    run('redundancy_simulation.py', output)
    run('stump_fredmd.py', november, output)
    run('redundancy_fredmd.py', november, output, '--jobs', args.jobs)
    run('margin_pairs.py', november, output, '--jobs', args.jobs)
    table_options = []
    if args.appendix:
        appendix = output / 'appendix'
        run('appendix_simulations.py', appendix, '--jobs', args.jobs)
        run('appendix_trees.py', DATA, appendix, '--jobs', args.jobs)
        run('appendix_trees.py', DATA, appendix, '--realtime', '--jobs', args.jobs)
        table_options = ['--appendix-results', appendix]
    run('make_tables.py', output, output / 'tables', *table_options)
    run('paper_figures.py', output, output / 'figures')
    if not args.skip_theory_figure:
        run('fig_theory.py', output / 'figures' / 'fig_theory.png')


if __name__ == '__main__':
    main()
