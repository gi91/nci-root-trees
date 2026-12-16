"""Fixed-vintage FRED-MD comparison of root rules and one-split forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm, rankdata

from root_rules import balanced_roots, cluster_labels, unique_columns


METHODS = ("CART", "Marginal", "NCI", "Filtered", "Balanced NCI")
WINDOWS = (60, 120)
LEAF_MIN = 5


def load_vintage(path):
    raw = pd.read_csv(path)
    codes = raw.iloc[0, 1:].astype(int)
    levels = raw.iloc[1:].set_index("sasdate").astype(float)
    levels.index = pd.to_datetime(levels.index, format="%m/%d/%Y")
    assert levels.index.is_unique
    steps = levels.index.year * 12 + levels.index.month
    assert np.all(np.diff(steps) == 1)
    transformed = {}
    for column, code in codes.items():
        series = levels[column]
        if code in (4, 5, 6, 7) and series.le(0).any():
            continue
        if code in (4, 5, 6):
            series = np.log(series)
        if code in (2, 5):
            series = series.diff()
        elif code in (3, 6):
            series = series.diff().diff()
        elif code == 7:
            series = (series / series.shift(1) - 1).diff()
        transformed[column] = series
    return pd.DataFrame(transformed)


def normal_scores(data):
    scores = ndtri(rankdata(data, axis=0) / (len(data) + 1))
    scores -= scores.mean(axis=0)
    norms = np.linalg.norm(scores, axis=0)
    return np.divide(scores, norms, out=np.zeros_like(scores), where=norms > 0)


def ranked_roots(x, y):
    n, p = x.shape
    zx, zy = normal_scores(x), normal_scores(y)
    correlations = zx.T @ zy
    abs_corr = abs(correlations)
    association = zx.T @ zx
    eigval, eigvec = np.linalg.eigh(association)
    eigval, eigvec = eigval[::-1], eigvec[:, ::-1]
    cap = min(10, n - 1, p - 1)
    k_grid = np.arange(cap + 1)
    trace = eigval.sum()
    residual_trace = np.maximum(trace - np.r_[0., eigval[:cap].cumsum()], 1e-14)
    penalty = (n + p) / (n * p) * np.log(min(n, p))
    k = int(np.argmin(np.log(residual_trace / p) + k_grid * penalty))
    u = eigvec[:, :k]
    common = u @ (u.T @ correlations)
    residual = correlations - common
    ss = (residual ** 2).sum(axis=0)
    shrinkage = np.maximum(0., 1 - residual_trace[k] / (n * np.maximum(ss, 1e-30)))
    filtered = common + residual * shrinkage
    links = abs(association)
    np.fill_diagonal(links, 0.)
    nci = abs_corr * (links @ abs_corr)
    roots = np.stack([abs_corr.argmax(axis=0), nci.argmax(axis=0), abs(filtered).argmax(axis=0)])
    factor_share = ((u.T @ correlations) ** 2 / eigval[:k, None]).sum(axis=0)
    strength = links.mean(axis=1) * p / (p - 1)
    return roots, abs_corr.max(axis=0) == 0., k, strength, factor_share


def best_splits(x, y, next_x, leaf_min=LEAF_MIN):
    """Best split for each candidate and target, fitted on training pairs."""
    n, p = x.shape
    means = y.mean(axis=0)
    order = np.argsort(x, axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    centered = y - means
    positions = np.arange(leaf_min, n - leaf_min + 1)
    if not positions.size:
        return np.full((p, y.shape[1]), -np.inf), np.broadcast_to(means, (p, y.shape[1])).copy()
    sums = np.cumsum(centered[order], axis=0)[positions - 1]
    gain = sums ** 2 * (n / (positions * (n - positions)))[:, None, None]
    valid = sorted_x[positions] > sorted_x[positions - 1]
    gain[~valid] = -np.inf
    best = gain.argmax(axis=0)
    location = positions[best]
    feat = np.arange(p)[:, None]
    target = np.arange(y.shape[1])
    gain_best = gain[best, feat, target]
    sums_best = sums[best, feat, target]
    left = sorted_x[location - 1, feat]
    right = sorted_x[location, feat]
    threshold = left + (right - left) / 2
    delta = np.where(next_x[:, None] <= threshold, sums_best / location, -sums_best / (n - location))
    return gain_best, means + np.where(np.isfinite(gain_best), delta, 0.)


def forecast_window(x, y, next_x, candidate_names, target_names, truth, date, n):
    gains, stump_forecasts = best_splits(x, y, next_x)
    other_roots, zero_outcome, k, strength, factor_share = ranked_roots(x, y)
    cart_roots = gains.argmax(axis=0)
    other_roots[:, zero_outcome] = cart_roots[zero_outcome]
    keep = unique_columns(np.vstack((x, next_x)))
    distinct = np.ascontiguousarray(normal_scores(x)[:, keep])
    signed = distinct.T @ distinct
    balanced, fallback = balanced_roots(distinct.T @ normal_scores(y), signed, cluster_labels(signed, .95))
    balanced = keep[balanced]
    balanced[zero_outcome] = cart_roots[zero_outcome]
    roots = np.vstack([cart_roots, other_roots, balanced])
    target = np.arange(y.shape[1])
    for method, root in zip(METHODS, roots):
        slope = (x[:, root] * (y - y.mean(axis=0))).sum(axis=0) / ((x[:, root] - x[:, root].mean(axis=0)) ** 2).sum(axis=0)
        linear = y.mean(axis=0) + slope * (next_x[root] - x[:, root].mean(axis=0))
        for i in target:
            yield (date, n, target_names[i], method, candidate_names[root[i]], k, truth[i],
                   stump_forecasts[root[i], i], linear[i], strength[root[i]], factor_share[i],
                   method == "Balanced NCI" and fallback[i])


def forecasts(data):
    x = data.to_numpy()
    names = data.columns.to_numpy()
    rows = []
    for n in WINDOWS:
        for end in range(n, len(x) - 1):
            date = data.index[end + 1]
            if date < pd.Timestamp("1964-01-01"):
                continue
            previous = x[end-n:end]
            y_all = x[end-n+1:end+1]
            future = x[end+1]
            available = np.isfinite(y_all)
            groups = {}
            for j in np.flatnonzero(np.isfinite(future)):
                mask = available[:, j]
                groups.setdefault(mask.tobytes(), []).append(j)
            for target_ids in groups.values():
                mask = available[:, target_ids[0]]
                if mask.sum() < 2 * LEAF_MIN:
                    continue
                x_window = previous[mask]
                y_window = y_all[np.ix_(mask, target_ids)]
                predictors = np.isfinite(x_window).all(axis=0) & np.isfinite(x[end])
                keep = np.flatnonzero(predictors)
                keep = keep[x_window[:, keep].std(axis=0) > 0]
                if len(keep) < 2:
                    continue
                rows.extend(forecast_window(x_window[:, keep], y_window, x[end, keep], names[keep], names[target_ids], future[target_ids], date, n))
        print(f"Finished {n}-month windows", flush=True)
    return pd.DataFrame(rows, columns=["date", "window", "target", "method", "root", "factors", "actual", "stump", "linear",
                                       "root_strength", "factor_share", "balanced_fallback"])


def hac_pvalue(values, dates, lags):
    average = values.mean()
    centered = values - average
    months = dates.year*12 + dates.month
    steps = months.to_numpy() - months.min()
    dense = np.zeros(steps.max() + 1)
    dense[steps] = centered
    length = len(values)
    variance = dense @ dense / length
    for lag in range(1, min(lags + 1, len(dense))):
        variance += 2 * (1 - lag / (lags + 1)) * (dense[lag:] @ dense[:-lag]) / length
    if variance <= 0:
        return 1. if average == 0 else 0.
    return 2 * norm.sf(abs(average * np.sqrt(length / variance)))


def bh(p):
    p = np.asarray(p)
    order = p.argsort()
    ranks = np.arange(1, len(p)+1)
    adjusted = np.minimum.accumulate((len(p) * p[order] / ranks)[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(1., adjusted)
    return out


def summarize(results):
    details = []
    split = pd.Timestamp("1985-02-01")
    for sample, subset in (("main", results[results.date >= split]), ("historical", results[results.date < split])):
        for (window, target), data in subset.groupby(["window", "target"]):
            data = data.sort_values("date")
            errors = data.assign(stump_error=(data.stump - data.actual)**2, linear_error=(data.linear - data.actual)**2)
            pivot = errors.pivot(index="date", columns="method", values=["stump_error", "linear_error", "root", "root_strength", "factor_share"])
            assert not pivot.isna().any().any()
            ref = pivot["stump_error"]["Marginal"].to_numpy(dtype=float)
            ref_linear = pivot["linear_error"]["Marginal"].to_numpy(dtype=float)
            months = pivot.index.year * 12 + pivot.index.month
            consecutive = np.diff(months) == 1
            assert ref.mean() > 0 and ref_linear.mean() > 0 and consecutive.any()
            for method in METHODS:
                loss = pivot["stump_error"][method].to_numpy(dtype=float) - ref
                root = pivot["root"][method].to_numpy()
                details.append((sample, window, target, method, len(ref), (root[1:] != root[:-1])[consecutive].mean(),
                                (loss + ref).mean() / ref.mean(), pivot["linear_error"][method].mean() / ref_linear.mean(),
                                (pivot["root_strength"][method] - pivot["root_strength"]["Marginal"]).mean(),
                                pivot["factor_share"][method].mean(), hac_pvalue(loss, pivot.index, 4), hac_pvalue(loss, pivot.index, 12)))
    targets = pd.DataFrame(details, columns=["sample", "window", "target", "method", "forecasts", "switch_rate", "stump_rel", "linear_rel",
                                             "strength_gap", "factor_share", "p4", "p12"])
    rows = []
    for (sample, window, method), data in targets.groupby(["sample", "window", "method"], sort=False):
        better, worse = data.stump_rel < 1, data.stump_rel > 1
        sig4, sig12 = bh(data.p4) < .05, bh(data.p12) < .05
        rows.append((sample, window, method, len(data), data.switch_rate.median(), data.stump_rel.median(), data.linear_rel.median(),
                     (data.strength_gap > 0).mean(),
                     (sig4 & better).sum(), (sig4 & worse).sum(), (sig12 & better).sum(), (sig12 & worse).sum()))
    summary = pd.DataFrame(rows, columns=["sample", "window", "method", "targets", "median_switch", "median_stump_rel", "median_linear_rel", "more_central",
                                         "better_bh4", "worse_bh4", "better_bh12", "worse_bh12"])
    return summary, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vintage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load_vintage(args.vintage)
    assert data.shape[1] == 125
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    origins = forecasts(data)
    summary, targets = summarize(origins)
    balanced = origins.loc[origins.method == "Balanced NCI"].copy()
    balanced["sample"] = np.where(balanced.date >= pd.Timestamp("1985-02-01"), "main", "historical")
    fallback = balanced.groupby(["sample", "window"], as_index=False).agg(
        forecasts=("balanced_fallback", "size"), fallback_count=("balanced_fallback", "sum"),
        fallback_share=("balanced_fallback", "mean"))
    fallback.to_csv(output / "stump_fallback.csv", index=False)
    summary.to_csv(output / "stump_summary.csv", index=False)
    targets.to_csv(output / "stump_by_target.csv", index=False)
    origins.to_csv(output / "stump_forecasts.csv.gz", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
