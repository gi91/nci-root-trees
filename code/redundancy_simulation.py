"""Controlled redundant-proxy experiment with a known informative block."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from redundancy_fredmd import METHODS, select_roots, unique_columns
from stump_fredmd import best_splits, normal_scores


def block_sample(rng, n, dependence):
    shocks = rng.normal(size=(n + 100, 11))
    shocks = np.sqrt(1 - dependence**2) * lfilter([1.], [1., -dependence], shocks, axis=0)[100:]
    f = shocks[:, :2]
    x = .75 * f[:, np.repeat([0, 1], 4)] + np.sqrt(1 - .75**2) * shocks[:, 2:10]
    y = f[:, 0] + .65 * f[:, 1] + .5 * shocks[:, 10]
    return x, y


def fitted_stump(x, y, test_x, minimum=5):
    order = np.argsort(x, kind="stable")
    y = y[order]
    n = len(y)
    indexes = np.arange(minimum, n - minimum + 1)
    centered = np.cumsum(y - y.mean())[indexes - 1]
    gain = n * centered**2 / (indexes * (n - indexes))
    valid = x[order[indexes]] > x[order[indexes - 1]]
    k = indexes[np.where(valid, gain, -np.inf).argmax()]
    if not valid.any():
        return np.full(len(test_x), y.mean())
    cutoff = (x[order[k - 1]] + x[order[k]]) / 2
    return np.where(test_x <= cutoff, y[:k].mean(), y[k:].mean())


def simulate(size, dependence, replications):
    # 0.99 is the population Pearson correlation of a noisy copy and its source.
    noise = np.sqrt(.99**-2 - 1.)
    rng = np.random.default_rng(20261209 + size * 100 + int(100 * dependence))
    designs = (("base", 0), ("exact", 5), ("exact", 10), ("near", 5), ("near", 10))
    records = []
    for replication in range(replications):
        X, y = block_sample(rng, size, dependence)
        X_test, y_test = block_sample(rng, 2000, 0.)
        copies = X[:, [4]] + noise * rng.normal(size=(size, 10))
        copies_test = X_test[:, [4]] + noise * rng.normal(size=(len(X_test), 10))
        zy = normal_scores(y[:, None])
        for kind, m in designs:
            if kind == "base":
                train, test = X, X_test
            else:
                added = np.repeat(X[:, [4]], m, axis=1) if kind == "exact" else copies[:, :m]
                added_test = np.repeat(X_test[:, [4]], m, axis=1) if kind == "exact" else copies_test[:, :m]
                train, test = np.column_stack((X, added)), np.column_stack((X_test, added_test))
            gain, _ = best_splits(train, y[:, None], test[0])
            roots = select_roots(normal_scores(train), zy, gain, unique_columns(train)).ravel()
            if kind == "base":
                base = roots.copy()
            if kind == "exact":
                np.testing.assert_array_equal(roots[[0, 1, 4, 5, 6]], base[[0, 1, 4, 5, 6]])
            for name, j in zip(METHODS, roots):
                forecast = fitted_stump(train[:, j], y, test[:, j])
                records.append((size, dependence, replication, kind, m, name, j < 4, np.mean((forecast - y_test)**2)))
    return pd.DataFrame(records, columns=["window", "serial", "replication", "kind", "copies", "method", "strong_block", "mse"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replications", type=int, default=1000)
    args = parser.parse_args()
    raw = pd.concat([simulate(n, r, args.replications) for n in (60, 120) for r in (0., .5)], ignore_index=True)
    base = raw[raw.kind == "base"].set_index(["window", "serial", "replication", "method"]).mse.rename("base_mse")
    paired = raw.join(base, on=["window", "serial", "replication", "method"])
    paired["mse_change"] = paired.mse / paired.base_mse - 1
    summary = paired.groupby(["window", "serial", "kind", "copies", "method"], as_index=False).agg(
        strong_block=("strong_block", "mean"), median_relative_mse_change=("mse_change", "median"))
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "redundancy_simulation_summary.csv", index=False)
    print(summary.query("copies in [0, 10] and serial == 0").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
