"""Assess exact and near-duplicate sensitivity of seven FRED-MD root rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from groups import GROUP
from root_rules import balanced_roots, cluster_labels, unique_columns
from stump_fredmd import WINDOWS, best_splits, load_vintage, normal_scores


METHODS = ("CART", "Marginal", "NCI", "Filtered", "Balanced NCI", "NCI-D", "Filtered-D")
MAIN_SEED = 20261207
CLUSTER_CUTOFF = 0.95
MAX_COPIES = 10
START = pd.Timestamp("1985-02-01")


@dataclass(frozen=True)
class Scenario:
    source: str = "none"
    kind: str = "base"
    copies: int = 0
    noise_rho: float = 1.


SCENARIOS = (Scenario(),) + tuple(
    Scenario(source, kind, copies, 1. if kind == "exact" else .99)
    for source, doses in (("PAYEMS", (1, 5, 10)), ("HOUST", (10,)))
    for kind in ("exact", "near") for copies in doses
) + tuple(Scenario(source, "near", 10, .95) for source in ("PAYEMS", "HOUST"))


def network_roots(R, r, n):
    p = len(R)
    links = abs(R)
    np.fill_diagonal(links, 0.)
    w = abs(r)
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    cap = min(10, n - 1, p - 1)
    trace = np.maximum(eigenvalues.sum() - np.r_[0., eigenvalues[:cap].cumsum()], 1e-14)
    k = (np.log(trace / p) + np.arange(cap + 1) * (n + p) / (n * p) * np.log(min(n, p))).argmin()
    u = eigenvectors[:, :k]
    projected = u @ (u.T @ r)
    residual = r - projected
    coefficient = np.maximum(0., 1 - trace[k] / (n * np.maximum((residual ** 2).sum(axis=0), 1e-30)))
    filtered = projected + coefficient * residual
    return (w * (links @ w)).argmax(axis=0), abs(filtered).argmax(axis=0)


def select_roots(z, zy, split_gain, unique, cutoff=CLUSTER_CUTOFF, *, with_clusters=False):
    r = z.T @ zy
    R = z.T @ z
    nci, filtered = network_roots(R, r, len(z))
    if len(unique) == z.shape[1]:
        distinct_correlation, distinct_r = R, r
        nci_d, filtered_d = nci, filtered
    else:
        distinct = np.ascontiguousarray(z[:, unique])
        distinct_correlation, distinct_r = distinct.T @ distinct, distinct.T @ zy
        nci_d, filtered_d = (unique[root] for root in network_roots(distinct_correlation, distinct_r, len(z)))
    clusters = cluster_labels(distinct_correlation, cutoff)
    balanced, _ = balanced_roots(distinct_r, distinct_correlation, clusters)
    cart = unique[split_gain[unique].argmax(axis=0)]
    marginal = unique[abs(distinct_r).argmax(axis=0)]
    roots = np.stack((cart, marginal, nci, filtered, unique[balanced], nci_d, filtered_d))
    no_association = abs(r).max(axis=0) == 0
    roots[1:, no_association] = roots[0, no_association]
    if with_clusters:
        return roots, clusters
    return roots


def perturbations(data, seed=MAIN_SEED):
    """Generate perturbations independently of later targets and evaluation errors."""
    near = {}
    rng = np.random.default_rng(seed)
    for name in ("PAYEMS", "HOUST"):
        x = data[name].to_numpy()
        historic_scale = data.loc["1964":"1984", name].std(ddof=1)
        assert historic_scale > 0
        noise = rng.normal(size=(len(data), MAX_COPIES))
        for nominal in (.99, .95):
            noise_scale = historic_scale * np.sqrt(nominal**-2 - 1.)
            near[name, nominal] = x[:, None] + noise_scale * noise
    return near


def run_window(data, n, scenarios, augmentation, cutoff):
    x = data.to_numpy()
    dates = data.index
    names = data.columns.to_list()
    labels = np.array([GROUP[name] for name in names])
    p = len(names)
    sums = np.zeros((len(scenarios), len(METHODS), p))
    counts = np.zeros(p, dtype=int)
    calendar = []
    correlations = [[] for _ in scenarios]
    diagnostics = []
    for t in range(n, len(x) - 1):
        if dates[t+1] < START:
            continue
        rows = np.arange(t-n, t)
        y_all = x[rows+1]
        y_test = x[t+1]
        observed = np.isfinite(y_all)
        masks = {}
        for j in np.flatnonzero(np.isfinite(y_test)):
            masks.setdefault(observed[:, j].tobytes(), []).append(j)
        group_switches = np.zeros((len(scenarios), len(METHODS)), dtype=int)
        var_switches = np.zeros_like(group_switches)
        total = 0
        for ids in masks.values():
            mask = observed[:, ids[0]]
            train = rows[mask]
            if len(train) < 10:
                continue
            X = x[train]
            keep = np.flatnonzero(np.isfinite(X).all(axis=0) & np.isfinite(x[t]))
            keep = keep[X[:, keep].std(axis=0) > 0]
            if len(keep) < 2:
                continue
            X = X[:, keep]
            y = y_all[np.ix_(mask, ids)]
            next_x = x[t, keep]
            base_X_all = np.vstack((X, next_x))
            zy = normal_scores(y)
            zx = normal_scores(X)
            base_gains, base_pred = best_splits(X, y, next_x)
            base_distinct = unique_columns(base_X_all)
            base_roots, base_clusters = select_roots(zx, zy, base_gains, base_distinct, cutoff, with_clusters=True)
            base_names = keep[base_roots]
            base_values = base_pred[base_roots, np.arange(len(ids))]
            counts[ids] += 1
            total += len(ids)
            for h, design in enumerate(scenarios):
                if design.kind == "base":
                    result_names, values = base_names, base_values
                else:
                    idx = names.index(design.source)
                    source = np.flatnonzero(keep == idx)
                    if not len(source):
                        raise RuntimeError(f"Design source {design.source} unavailable at {dates[t]}")
                    source = int(source[0])
                    copies = design.copies
                    if design.kind == "exact":
                        z_new = np.repeat(zx[:, [source]], copies, axis=1)
                        additions = np.repeat(base_X_all[:, [source]], copies, axis=1)
                        gain_new = np.repeat(base_gains[[source]], copies, axis=0)
                        pred_new = np.repeat(base_pred[[source]], copies, axis=0)
                    else:
                        augmented = augmentation[design.source, design.noise_rho]
                        additions = augmented[np.r_[train, t], :copies]
                        z_new = normal_scores(additions[:-1])
                        gain_new, pred_new = best_splits(additions[:-1], y, additions[-1])
                    correlations[h].extend(abs(zx[:, source] @ z_new))
                    distinct = unique_columns(np.hstack((base_X_all, additions)))
                    choose, clusters = select_roots(np.hstack((zx, z_new)), zy, np.vstack((base_gains, gain_new)),
                                                    distinct, cutoff, with_clusters=True)
                    result_names = np.r_[keep, np.repeat(idx, copies)][choose]
                    values = np.vstack((base_pred, pred_new))[choose, np.arange(len(ids))]
                    if design.kind == "exact":
                        invariant = [0, 1, 4, 5, 6]
                        np.testing.assert_array_equal(result_names[invariant], base_names[invariant])
                        np.testing.assert_array_equal(values[invariant], base_values[invariant])
                    if design.kind == "near" and copies == MAX_COPIES:
                        # Each diagnostic observation is a date and distinct usable set of rows.
                        original = clusters[:len(base_distinct)]
                        preserved = np.array_equal(original[:, None] == original, base_clusters[:, None] == base_clusters)
                        old_paths = np.hstack((base_X_all, additions))[:, distinct]
                        source_group = clusters[np.flatnonzero((old_paths == base_X_all[:, [source]]).all(axis=0))[0]]
                        copy_locations = [(old_paths == additions[:, [j]]).all(axis=0).argmax() for j in range(copies)]
                        copy_share = np.mean(clusters[copy_locations] == source_group)
                        changed = labels[result_names] != labels[base_names]
                        pair_rho = abs(z_new.T @ z_new)[np.triu_indices(copies, 1)]
                        src_rho = abs(zx[:, source] @ z_new)
                        diagnostics.append((dates[t+1], n, h, design.source, design.noise_rho,
                                            copy_share == 1, copy_share, not preserved, copy_share == 1 and preserved,
                                            len(ids), changed[5].sum(), changed[4].sum(), src_rho, pair_rho))
                sums[h][:, ids] += (values - y_test[ids]) ** 2
                group_switches[h] += (labels[result_names] != labels[base_names]).sum(axis=1)
                var_switches[h] += (result_names != base_names).sum(axis=1)
        assert total > 0
        for h, design in enumerate(scenarios):
            for k, method in enumerate(METHODS):
                calendar.append((dates[t+1], n, h, method, total, group_switches[h, k], var_switches[h, k]))

    summary, targets = [], []
    calendar = pd.DataFrame(calendar, columns=["date", "window", "scenario", "method", "forecasts", "group_changes", "source_changes"])
    for h, design in enumerate(scenarios):
        design_rows = calendar[calendar.scenario == h]
        base = sums[0]
        marg = base[METHODS.index("Marginal")]
        assert np.all(counts > 0) and np.all(base > 0)
        for k, method in enumerate(METHODS):
            own, marginal = sums[h, k] / base[k], sums[h, k] / marg
            for j, name in enumerate(names):
                targets.append((n, h, method, name, counts[j], own[j], marginal[j]))
            results = design_rows[design_rows.method == method]
            totals = results[["forecasts", "group_changes", "source_changes"]].sum()
            summary.append((n, h, design.source, design.kind, design.copies, design.noise_rho, method, totals.forecasts,
                            totals.source_changes / totals.forecasts, totals.group_changes / totals.forecasts,
                            np.median(own), np.median(marginal),
                            np.median(correlations[h]) if correlations[h] else np.nan))
    cols = ["window", "scenario", "source", "kind", "copies", "nominal_rho", "method", "forecasts", "source_change",
            "group_change", "median_mse_over_own_base", "median_mse_over_marginal_base", "median_training_rho"]
    detailcols = ["window", "scenario", "method", "target", "forecasts", "mse_over_own_base", "mse_over_marginal_base"]
    diagnostic_cols = ["date", "window", "scenario", "source", "nominal_rho", "all_with_source", "copy_share",
                       "partition_changes", "both_conditions", "forecasts", "nci_d_changes", "balanced_changes",
                       "source_copy_rho", "copy_copy_rho"]
    return (pd.DataFrame(summary, columns=cols), pd.DataFrame(targets, columns=detailcols), calendar,
            pd.DataFrame(diagnostics, columns=diagnostic_cols))


def block_intervals(calendar, scenarios):
    rng = np.random.default_rng(20261208)
    rows = []
    for (n, h), data in calendar.groupby(["window", "scenario"]):
        if scenarios[h].kind == "base":
            continue
        wide = data.pivot(index="date", columns="method", values="group_changes")
        weights = data.groupby("date").forecasts.first().reindex(wide.index).to_numpy()
        series = (wide["NCI-D"] - wide["Balanced NCI"]).to_numpy()
        T = len(wide)
        assert (np.diff(wide.index.year*12 + wide.index.month) == 1).all()
        for length in (24, 60):
            start = rng.integers(T-length+1, size=(5000, int(np.ceil(T/length))))
            index = (start[:, :, None] + np.arange(length)).reshape(len(start), -1)[:, :T]
            boot = series[index].sum(axis=1) / weights[index].sum(axis=1)
            lo, hi = np.quantile(boot, [.025, .975])
            rows.append((n, h, length, series.sum()/weights.sum(), lo, hi))
    return pd.DataFrame(rows, columns=["window", "scenario", "block", "group_change_diff_nci_d_minus_balanced", "lower", "upper"])


def summarize_diagnostics(diagnostics):
    summary, conditional = [], []
    keys = ["window", "source", "nominal_rho"]
    for key, rows in diagnostics.groupby(keys):
        summary.append((*key, len(rows), np.median(np.concatenate(rows.source_copy_rho.tolist())),
                        np.median(np.concatenate(rows.copy_copy_rho.tolist())), rows.all_with_source.mean(),
                        rows.copy_share.mean(), rows.partition_changes.mean(), rows.both_conditions.mean()))
        for condition, subset in rows.groupby("both_conditions"):
            count = subset.forecasts.sum()
            conditional.append((*key, condition, count, count / rows.forecasts.sum(),
                                subset.nci_d_changes.sum() / count, subset.balanced_changes.sum() / count))
    return (pd.DataFrame(summary, columns=keys + ["fits", "source_copy_rho", "copy_copy_rho", "all_with_source",
                                                 "copy_share", "partition_changes", "both_conditions"]),
            pd.DataFrame(conditional, columns=keys + ["both_conditions", "forecasts", "forecast_share",
                                                     "nci_d_group_change", "balanced_group_change"]))


def run_configuration(data, n, cutoff, seed, full):
    scenarios = SCENARIOS if full else tuple(s for s in SCENARIOS
        if s.kind == "base" or (s.kind == "near" and s.copies == 10 and s.noise_rho == .99))
    result = run_window(data, n, scenarios, perturbations(data, seed), cutoff)
    print(f"Finished {n}-month windows, cutoff {cutoff:.2f}, seed {seed}", flush=True)
    return scenarios, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vintage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--main-only", action="store_true", help="Skip the four sensitivity configurations")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    data = load_vintage(args.vintage)
    assert data.shape[1] == 125 and set(data.columns) <= set(GROUP)
    main = (CLUSTER_CUTOFF, MAIN_SEED)
    configs = [main]
    if not args.main_only:
        configs += [(0.90, MAIN_SEED), (0.98, MAIN_SEED), (0.95, 20261217), (0.95, 20261227)]
    args.output.mkdir(parents=True, exist_ok=True)
    sensitivity, confidence = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {(cutoff, seed, n): executor.submit(run_configuration, data, n, cutoff, seed, (cutoff, seed) == main)
                   for cutoff, seed in configs for n in WINDOWS}
        for cutoff, seed in configs:
            runs = [futures[cutoff, seed, n].result() for n in WINDOWS]
            summary, targets, calendar, diagnostics = (pd.concat(part, ignore_index=True)
                for part in zip(*(result for _, result in runs)))
            intervals = block_intervals(calendar, runs[0][0])
            names = summary[["scenario", "source", "kind", "copies", "nominal_rho"]].drop_duplicates()
            selected = names.query("kind == 'near' and copies == 10 and nominal_rho == .99")
            rates = summary.merge(selected, on=["scenario", "source", "kind", "copies", "nominal_rho"]).pivot(index=["window", "scenario", "source"], columns="method", values="group_change")
            diff = (rates["NCI-D"] - rates["Balanced NCI"]).rename("difference").reset_index().drop(columns="scenario")
            sensitivity.append(diff.assign(cutoff=cutoff, seed=seed))
            confidence.append(intervals.merge(selected, on="scenario").assign(cutoff=cutoff, seed=seed))
            if (cutoff, seed) == main:
                clusters, conditional = summarize_diagnostics(diagnostics)
                for name, result in (("redundancy_summary", summary), ("redundancy_targets", targets),
                                     ("redundancy_monthly", calendar), ("redundancy_intervals", intervals),
                                     ("cluster_diagnostics", clusters), ("cluster_conditional", conditional)):
                    result.to_csv(args.output / f"{name}.csv", index=False)
    pd.concat(sensitivity, ignore_index=True).to_csv(args.output / "cluster_sensitivity.csv", index=False)
    pd.concat(confidence, ignore_index=True).to_csv(args.output / "cluster_sensitivity_intervals.csv", index=False)


if __name__ == "__main__":
    main()
