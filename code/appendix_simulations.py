"""Complementary Monte Carlo designs of the appendix (one-factor design and Table 6)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from appendix_trees import RULES, fit_pruned
from redundancy_fredmd import network_roots
from stump_fredmd import normal_scores
from upstream.nci_root import BLK, KAPPA, NB, P, REL, simulate


def one_factor(job):
    n, loading, replications = job
    loadings = np.linspace(.6 * loading, loading, 30)
    levels = (.25, .5, 1., 2.)
    rng = np.random.default_rng(np.random.SeedSequence([20000, n, round(100 * loading)]))
    counts = np.zeros((3, len(levels)))
    for _ in range(replications):
        factor = rng.normal(size=n)
        x = factor[:, None] * loadings + rng.normal(size=(n, 30)) * np.sqrt(1 - loadings ** 2)
        y = factor[:, None] + rng.normal(size=(n, 1)) * np.array(levels)
        z = normal_scores(x)
        associations = z.T @ normal_scores(y)
        nci, filtered = network_roots(z.T @ z, associations, n)
        selected = np.stack((abs(associations).argmax(axis=0), nci, filtered))
        counts += selected == len(loadings) - 1
    return [(n, loading, sigma, method, count / replications)
            for method, row in zip(RULES[1:], counts) for sigma, count in zip(levels, row)]


def draw_blocks(rng, n, other_size):
    factors = rng.normal(size=(n, 2))
    block = np.repeat((0, 1), (3, int(other_size)))
    predictors = .8 * factors[:, block] + .6 * rng.normal(size=(n, len(block)))
    y = factors[:, 0] + .6 * factors[:, 1] + rng.normal(size=n)
    return predictors, y


def draw_isolated(rng, n, amplitude):
    factors = rng.normal(size=(n, NB))
    global_factor = rng.normal(size=(n, 1))
    loadings = .85 * REL
    mixture = np.sqrt(1 - KAPPA) * factors[:, BLK] + np.sqrt(KAPPA) * global_factor
    x = mixture * loadings + np.sqrt(1 - loadings ** 2) * rng.normal(size=(n, P))
    independent = rng.normal(size=n)
    return (np.column_stack((x, independent)),
            amplitude * independent + factors[:, 0] + .5 * rng.normal(size=n))


def tree_experiment(job):
    design, parameter, n, replications, n_test = job
    hits = np.zeros(len(RULES))
    paired_loss = np.zeros(len(RULES))
    design_code = ('blocks', 'isolated', 'nonlinear').index(design)
    for rep in range(replications):
        rng = np.random.default_rng(np.random.SeedSequence([20261208, design_code, n, round(parameter * 100), rep]))
        if design == 'blocks':
            x, y = draw_blocks(rng, n, parameter)
            test, truth = draw_blocks(rng, n_test, parameter)
        elif design == 'isolated':
            x, y = draw_isolated(rng, n, parameter)
            test, truth = draw_isolated(rng, n_test, parameter)
        else:
            x, y, test, truth = simulate(int(rng.integers(2**32)), parameter, n, 'reg', n_test)
        folds = rng.permutation(np.arange(n) % 5)
        root, prediction = fit_pruned(x, y, test, folds)
        if design == 'blocks':
            hits += root < 3
        elif design == 'isolated':
            hits += root == P
        losses = ((prediction - truth[:, None]) ** 2).mean(axis=0)
        paired_loss += losses / losses[0]
    return [(design, parameter, n, method, hits[i] / replications if design != 'nonlinear' else np.nan,
             paired_loss[i] / replications) for i, method in enumerate(RULES)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--one-factor-reps', type=int, default=2000)
    parser.add_argument('--tree-reps', type=int, default=200)
    parser.add_argument('--test-size', type=int, default=5000)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if min(args.one_factor_reps, args.tree_reps, args.test_size, args.jobs) < 1:
        parser.error('All repetition, sample-size and worker counts must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    cells = [('blocks', p, n) for p in (3, 10, 20, 40) for n in (100, 300)]
    cells += [('isolated', a, n) for a in (.5, 1., 1.3) for n in (60, 100, 300)]
    cells += [('nonlinear', loading, n) for loading in (.6, .85) for n in (100, 300)]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        one = list(executor.map(one_factor, [(100, .85, args.one_factor_reps)]))
        trees = executor.map(tree_experiment, [(*cell, args.tree_reps, args.test_size) for cell in cells])
        one_table = pd.DataFrame(one[0], columns=['n', 'loading', 'sigma', 'method', 'correct_root_share'])
        tree_table = pd.DataFrame([row for group in trees for row in group], columns=[
            'design', 'parameter', 'n', 'method', 'correct_root_share', 'mean_paired_mse_over_cart'])
    one_table.to_csv(args.output / 'appendix_one_factor.csv', index=False)
    tree_table.to_csv(args.output / 'appendix_simulations.csv', index=False)


if __name__ == '__main__':
    main()
