"""Coverage of the group-score margin condition and removal of one of two similar FRED-MD predictors.

Two checks on the November 2026 vintage, one-split forecasts, 60- and 120-month windows, forecast months from
February 1985:

1. Margin condition (Proposition 6). Ten near copies of PAYEMS or HOUST at nominal correlation 0.99 or 0.95 are
   added to the panel. For each fit (forecast month and set of training rows) the script records whether the
   structural requirements hold: the copies are distinct columns, they join the cluster of the source series,
   and the original predictors keep their partition. When they hold, each target's forecast is certified if the
   winning group's score minus its bound exceeds every competitor's score plus its bound.
2. Observed pairs. The most correlated within-group pair in 1964-1984 and the most correlated housing pair are
   selected. Each fit is repeated after removing one member of the pair, with the same estimation rows, targets
   and dates, for the marginal, NCI-D and balanced NCI rules.

Usage: python code/margin_pairs.py VINTAGE_CSV OUTPUT_DIR [--jobs 2]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from groups import GROUP
from redundancy_fredmd import CLUSTER_CUTOFF, MAX_COPIES, START, perturbations
from root_rules import cluster_labels, unique_columns
from stump_fredmd import WINDOWS, best_splits, load_vintage, normal_scores

SOURCES = ("PAYEMS", "HOUST")
NOMINAL = (0.99, 0.95)
METHODS = ("Marginal", "NCI-D", "Balanced NCI")
PRE = slice("1964-01-01", "1984-12-01")


def membership(labels):
    _, first = np.unique(labels, return_index=True)
    return labels[:, None] == labels[np.sort(first)]


def group_scores(associations, correlation, members):
    averages = members / members.sum(axis=0)
    a = averages.T @ abs(associations)
    links = averages.T @ abs(correlation) @ averages
    np.fill_diagonal(links, 0.)
    return a, links, a * (links @ a), averages


def balanced(associations, correlation, labels):
    members = membership(labels)
    absolute = abs(associations)
    *_, scores, _ = group_scores(associations, correlation, members)
    winners = members[:, scores.argmax(axis=0)]
    roots = np.where(winners, absolute, -np.inf).argmax(axis=0)
    fallback = (scores != 0).sum(axis=0) == 0
    return np.where(fallback, absolute.argmax(axis=0), roots)


def panel_roots(correlation, associations, labels, cart):
    absolute = abs(associations)
    links = abs(correlation)
    np.fill_diagonal(links, 0.)
    roots = np.stack((absolute.argmax(axis=0), (absolute * (links @ absolute)).argmax(axis=0),
                      balanced(associations, correlation, labels)))
    no_signal = (absolute != 0).sum(axis=0) == 0
    if no_signal.any():
        roots[:, no_signal] = cart[no_signal]
    return roots


def margin_counts(z, zy, raw, original, base, source, additions):
    """Structure flag, certified forecasts and cluster switches for one fit and one near-copy design."""
    augmented = unique_columns(np.hstack((raw, additions)))
    p = len(original)
    assert np.array_equal(augmented[:p], original)
    z_all = np.hstack((z, normal_scores(additions[:-1])))[:, augmented]
    correlation_all = z_all.T @ z_all
    labels = cluster_labels(correlation_all, CLUSTER_CUTOFF)
    new = p + np.arange(MAX_COPIES)
    same_partition = np.array_equal(labels[:p, None] == labels[None, :p], base["labels"][:, None] == base["labels"][None, :])
    if not (same_partition and len(augmented) == p + MAX_COPIES and (labels[new] == labels[source]).all()):
        return 0, 0, 0
    members = base["members"]
    group = np.flatnonzero(members[source])[0]
    alpha = MAX_COPIES / (members[:, group].sum() + MAX_COPIES)
    a, links, scores, averages = base["fit"]
    others = np.arange(len(links)) != group
    associations_all = z_all.T @ zy
    epsilon_a = abs(abs(associations_all[new]).mean(axis=0) - a[group])
    copy_links = abs(correlation_all[np.ix_(new, np.arange(p))]).mean(axis=0) @ averages
    epsilon_m = max(0., abs(copy_links[others] - links[group, others]).max(initial=0.))
    weights = a.copy()
    weights[group] = a[others].sum(axis=0)
    bounds = weights * alpha * (epsilon_a + epsilon_m)
    targets = np.arange(zy.shape[1])
    winners = scores.argmax(axis=0)
    slack = (scores[winners, targets] - bounds[winners, targets]) - scores - bounds
    slack[winners, targets] = np.inf
    passes = (slack > 0).all(axis=0) & (scores[winners, targets] > 0)
    new_roots = balanced(associations_all, correlation_all, labels)
    _, representatives = np.unique(base["labels"], return_index=True)
    representatives = np.sort(representatives)
    switches = labels[new_roots] != labels[representatives[winners]]
    assert not (passes & switches).any()
    return 1, int(passes.sum()), int(switches.sum())


def choose_pairs(data):
    pre = data.loc[PRE]
    names = data.columns.to_list()
    rows = []
    for i, j in combinations(range(len(names)), 2):
        if GROUP[names[i]] != GROUP[names[j]]:
            continue
        sample = pre.iloc[:, [i, j]].dropna().to_numpy()
        if len(sample) < 200:
            continue
        z = normal_scores(sample)
        rows.append((abs(z[:, 0] @ z[:, 1]), names[i], names[j], GROUP[names[i]], len(sample)))
    pairs = pd.DataFrame(rows, columns=["pre_1985_abs_rho", "left", "right", "economic_group", "months"])
    pairs = pairs.sort_values(["pre_1985_abs_rho", "left", "right"], ascending=False).reset_index(drop=True)
    return pd.concat([pairs.iloc[[0]], pairs[pairs.economic_group == "Housing"].iloc[[0]]], ignore_index=True)


def fit_window(data, n, pairs, near):
    x = data.to_numpy()
    dates = data.index
    names = np.array(data.columns)
    p_all = x.shape[1]
    designs = [(l, r, rem) for l, r in zip(pairs.left, pairs.right) for rem in (l, r)]
    D, M = len(designs), len(METHODS)
    totals = np.zeros((M, D)); changes = np.zeros((M, D)); indirect = np.zeros((M, D))
    base_sse = np.zeros((p_all, M, D)); reduced_sse = np.zeros((p_all, M, D))
    counts = np.zeros((p_all, D), dtype=int)
    pair_rho = [[] for _ in designs]
    months = np.zeros((len(x), D), dtype=bool)
    fits = []
    configurations = [(rho, source) for source in SOURCES for rho in NOMINAL]
    for t in range(n, len(x) - 1):
        if dates[t + 1] < START:
            continue
        rows = np.arange(t - n, t)
        y_all, truth = x[rows + 1], x[t + 1]
        observed = np.isfinite(y_all)
        masks = {}
        for j in np.flatnonzero(np.isfinite(truth)):
            masks.setdefault(observed[:, j].tobytes(), []).append(j)
        for ids in masks.values():
            ids = np.array(ids)
            mask = observed[:, ids[0]]
            train = rows[mask]
            if len(train) < 10:
                continue
            x_train = x[train]
            keep = np.flatnonzero(np.isfinite(x_train).all(axis=0) & np.isfinite(x[t]))
            keep = keep[(x_train[:, keep] != x_train[0, keep]).any(axis=0)]
            if len(keep) < 2:
                continue
            both = np.r_[train, t]
            raw = x[np.ix_(both, keep)]
            original = unique_columns(raw)
            reg = raw[:, original]
            eligible = names[keep][original]
            z = normal_scores(raw[:-1])
            y = y_all[np.ix_(mask, ids)]
            zy = normal_scores(y)
            zb = z[:, original]
            correlation = zb.T @ zb
            associations = zb.T @ zy
            labels = cluster_labels(correlation, CLUSTER_CUTOFF)
            members = membership(labels)
            base = {"labels": labels, "members": members, "fit": group_scores(associations, correlation, members)}
            for rho, source in configurations:
                position = int(np.flatnonzero(eligible == source)[0])
                additions = near[source, rho][both]
                s, c, w = margin_counts(z, zy, raw, original, base, position, additions)
                fits.append((n, source, rho, dates[t + 1], ids[0], len(ids), bool(s), c, w))
            matched = [d for d, (l, r, _) in enumerate(designs) if l in eligible and r in eligible]
            if not matched:
                continue
            gains, forecasts = best_splits(reg[:-1], y, reg[-1])
            cart = gains.argmax(axis=0)
            roots = panel_roots(correlation, associations, labels, cart)
            cols = np.arange(len(ids))
            base_error = (forecasts[roots, cols] - truth[ids]) ** 2
            base_groups = np.vectorize(GROUP.get)(eligible[roots])
            for d in matched:
                removed = int(np.flatnonzero(eligible == designs[d][2])[0])
                candidates = np.delete(np.arange(len(eligible)), removed)
                small = correlation[np.ix_(candidates, candidates)]
                small_cart = gains[candidates].argmax(axis=0)
                reduced = candidates[panel_roots(small, associations[candidates], cluster_labels(small, CLUSTER_CUTOFF), small_cart)]
                new_error = (forecasts[reduced, cols] - truth[ids]) ** 2
                switch = base_groups != np.vectorize(GROUP.get)(eligible[reduced])
                totals[:, d] += len(ids)
                changes[:, d] += switch.sum(axis=1)
                indirect[:, d] += (switch & (roots != removed)).sum(axis=1)
                base_sse[ids, :, d] += base_error.T
                reduced_sse[ids, :, d] += new_error.T
                counts[ids, d] += 1
                l, r = (int(np.flatnonzero(eligible == s)[0]) for s in designs[d][:2])
                pair_rho[d].append((abs(correlation[l, r]), len(ids)))
                months[t + 1, d] = True
    natural = []
    for d, (l, r, rem) in enumerate(designs):
        present = counts[:, d] > 0
        ratios = reduced_sse[present, :, d] / base_sse[present, :, d]
        assert np.isfinite(ratios).all() and (totals[:, d] == counts[:, d].sum()).all()
        values, weights = np.array(pair_rho[d]).T
        for m, method in enumerate(METHODS):
            natural.append((n, l, r, rem, method, totals[m, d], months[:, d].sum(), present.sum(),
                            np.median(np.repeat(values, weights.astype(int))), changes[m, d] / totals[m, d],
                            indirect[m, d] / totals[m, d], np.median(ratios[:, m]), np.quantile(ratios[:, m], .1),
                            np.quantile(ratios[:, m], .9), (ratios[:, m] > 1.05).mean()))
    fits = pd.DataFrame(fits, columns=["window", "source", "nominal_rho", "forecast_month", "mask_first_target", "forecasts",
                                       "structure", "certified", "cluster_switches_given_structure"])
    natural = pd.DataFrame(natural, columns=["window", "left", "right", "removed", "method", "forecasts", "months", "targets",
                                             "median_train_abs_rho", "group_switch_share", "group_switch_without_full_root_removal",
                                             "median_mse_one_over_both", "p10_mse_one_over_both", "p90_mse_one_over_both",
                                             "share_targets_mse_increase_over_5pct"])
    return fits, natural


def summarize(fits):
    out = []
    for (n, source, rho), b in fits.groupby(["window", "source", "nominal_rho"]):
        eligible = b.forecasts[b.structure].sum()
        certified = b.certified.sum()
        out.append((n, source, rho, len(b), b.structure.sum(), b.forecasts.sum(), eligible, certified,
                    certified / eligible if eligible else np.nan, certified / b.forecasts.sum(),
                    b.cluster_switches_given_structure.sum()))
    return pd.DataFrame(out, columns=["window", "source", "nominal_rho", "fits", "fits_with_structure", "forecasts",
                                      "forecasts_with_structure", "certified_forecasts", "certified_given_structure",
                                      "certified_share_all", "cluster_switches_given_structure"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vintage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    data = load_vintage(args.vintage)
    assert data.shape[1] == 125
    pairs = choose_pairs(data)
    near = perturbations(data)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(fit_window, *zip(*[(data, n, pairs, near) for n in WINDOWS])))
    fits = pd.concat([f for f, _ in results], ignore_index=True)
    natural = pd.concat([v for _, v in results], ignore_index=True).sort_values(["window", "left", "right", "removed", "method"])
    args.output.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output / "selected_pairs.csv", index=False)
    fits.to_csv(args.output / "margin_by_fit.csv", index=False)
    summarize(fits).to_csv(args.output / "margin_summary.csv", index=False)
    natural.to_csv(args.output / "natural_pairs_summary.csv", index=False)
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
