"""Fixed-vintage and real-time full-tree exercises of the appendix (Tables 7 and 8).

Numerical choices that the manuscript does not state are listed in README.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

from redundancy_fredmd import network_roots
from stump_fredmd import best_splits, hac_pvalue, load_vintage, normal_scores
from upstream.nci_root import AGRID, RootedTree


RULES = ("CART", "Marginal", "NCI", "Filtered")
TARGETS = ("INDPRO", "CPIAUCSL")
LASSO_GRID = np.geomspace(1., .01, 50)
LASSO_TOLERANCE = 1e-4
BOOTSTRAP_SEED = 20261208


def rank_roots(x, y):
    xx, yy = normal_scores(x), normal_scores(y[:, None])
    associations = xx.T @ yy
    cart = best_splits(x, y[:, None], x[0])[0].argmax()
    if np.max(abs(associations)) == 0:
        return np.full(len(RULES), cart)
    nci, spectral = network_roots(xx.T @ xx, associations, len(y))
    return np.array([cart, abs(associations).argmax(), nci[0], spectral[0]])


def fit_pruned(x, y, next_x, folds):
    """Re-estimate all root rules within each fold before selecting penalties."""
    errors = np.zeros((len(RULES), len(AGRID)))
    for fold in np.unique(folds):
        test = folds == fold
        train_x, train_y = x[~test], y[~test]
        for k, root in enumerate(rank_roots(train_x, train_y)):
            model = RootedTree("reg").fit(train_x, train_y, root)
            for i, penalty in enumerate(AGRID):
                errors[k, i] += np.mean((model.predict(x[test], penalty) - y[test]) ** 2)
    roots = rank_roots(x, y)
    fits = [RootedTree("reg").fit(x, y, root).predict(next_x, AGRID[errors[k].argmin()])
            for k, root in enumerate(roots)]
    return roots, np.column_stack(fits)


def autoregression(y, origin, n):
    """Select 0 to 6 lags by BIC on common training rows and forecast one month."""
    index = np.arange(max(6, origin - n + 1), origin + 1)
    lagged = y[index[:, None] - np.arange(1, 7)]
    valid = np.isfinite(y[index]) & np.isfinite(lagged).all(axis=1)
    actual = y[index][valid]
    matrix = np.column_stack((np.ones(len(actual)), lagged[valid]))
    future = np.r_[1., y[origin - np.arange(6)]]
    candidates = []
    for width in range(1, 8):
        if not np.isfinite(future[:width]).all():
            break
        coeff = np.linalg.lstsq(matrix[:, :width], actual, rcond=None)[0]
        variance = np.mean((matrix[:, :width] @ coeff - actual) ** 2)
        bic = len(actual) * np.log(max(variance, np.finfo(float).tiny)) + width * np.log(len(actual))
        candidates.append((bic, future[:width] @ coeff))
    return min(candidates)[1]


def lasso_forecast(x, y, next_x, folds):
    def path(train_x, train_y, test_x):
        mean = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1.
        z = (train_x - mean) / scale
        target = train_y - train_y.mean()
        maximum = np.max(abs(z.T @ target)) / len(target)
        if maximum == 0:
            return np.full((len(test_x), len(LASSO_GRID)), train_y.mean())
        # Unconverged grid points are excluded from cross-validation and final selection.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            _, coefficients, gaps = lasso_path(z, target, alphas=maximum * LASSO_GRID,
                                               max_iter=20000, tol=LASSO_TOLERANCE)
        predictions = (test_x - mean) / scale @ coefficients + train_y.mean()
        allowed_gap = LASSO_TOLERANCE * np.mean(target ** 2)
        predictions[:, gaps > allowed_gap] = np.inf
        return predictions

    errors = np.zeros(len(LASSO_GRID))
    for fold in np.unique(folds):
        test = folds == fold
        errors += ((path(x[~test], y[~test], x[test]) - y[test, None]) ** 2).mean(axis=0)
    prediction = path(x, y, next_x)[0]
    errors[~np.isfinite(prediction)] = np.inf
    return prediction[errors.argmin()]


def bootstrap_agreement(x, y, roots, draws, rng):
    if not draws:
        return np.full(len(RULES), np.nan)
    block = int(np.ceil(len(y) ** (1 / 3)))
    starts = rng.integers(len(y) - block + 1, size=(draws, int(np.ceil(len(y) / block))))
    rows = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :len(y)]
    return np.mean(np.stack([rank_roots(x[idx], y[idx]) for idx in rows]) == roots, axis=0)


@lru_cache(maxsize=3)
def read_panel(path):
    x = load_vintage(path)
    levels = pd.read_csv(path, usecols=["sasdate", *TARGETS]).iloc[1:].set_index("sasdate").astype(float)
    levels.index = pd.to_datetime(levels.index, format="%m/%d/%Y")
    y = 100 * np.log(levels).diff()
    return x, y


def predict_month(job):
    date, path, final_path, first_path, windows, draws, realtime = job
    x, y = read_panel(path)
    actual = read_panel(final_path)[1].loc[date]
    first = read_panel(first_path)[1].reindex([date]).iloc[0] if first_path else actual
    origin = x.index.get_loc(date - pd.offsets.MonthBegin())
    records = []
    for n in windows:
        for j, target in enumerate(TARGETS):
            train = x.iloc[origin - n:origin].to_numpy()
            train_y = y[target].iloc[origin - n + 1:origin + 1].to_numpy()
            future_x = x.iloc[[origin]].to_numpy()
            observed = np.isfinite(train_y)
            train, train_y = train[observed], train_y[observed]
            eligible = np.flatnonzero(np.isfinite(train).all(axis=0) & np.isfinite(future_x[0]))
            eligible = eligible[train[:, eligible].std(axis=0) > 0]
            if len(train) < 15 or len(eligible) == 0 or not np.isfinite(actual[target]):
                continue
            train, future_x = train[:, eligible], future_x[:, eligible]
            folds = np.arange(len(train)) * 5 // len(train)
            roots, predictions = fit_pruned(train, train_y, future_x, folds)
            ar = autoregression(y[target].to_numpy(), origin, n)
            lasso = np.nan if realtime else lasso_forecast(train, train_y, future_x, folds)
            rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, date.year, date.month, n, j]))
            agree = bootstrap_agreement(train, train_y, roots, draws if n in (60, 120) else 0, rng)
            for k, method in enumerate(RULES):
                series = train[:, roots[k]]
                slope = np.linalg.lstsq(np.c_[np.ones(len(series)), series], train_y, rcond=None)[0]
                univariate = slope @ [1., future_x[0, roots[k]]]
                records.append((date, n, target, method, x.columns[eligible[roots[k]]], agree[k],
                                actual[target], first[target], predictions[0, k], univariate, ar, lasso))
    return records


def archive_vintages(archive, directory):
    paths = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename).name
        if name.startswith('Historical vintages') and name.endswith('.zip'):
            with ZipFile(BytesIO(archive.read(member))) as inner:
                paths.update(archive_vintages(inner, directory))
            continue
        match = re.search(r'(\d{4})[-m](\d{2})\.csv$', name)
        if match:
            month = '-'.join(match.groups())
            path = directory / (month + '.csv')
            path.write_bytes(archive.read(member))
            paths[month] = path
    return paths


def summarize(data, realtime):
    records = []
    for (target, n, method), rows in data.groupby(['target', 'window', 'method']):
        rows = rows.sort_values('date')
        months = np.asarray(rows.date, dtype='datetime64[M]').astype(int)
        root = rows.root.to_numpy()
        adjacent = np.diff(months) == 1
        changes = np.mean((root[1:] != root[:-1])[adjacent]) if adjacent.any() else np.nan
        loss_rows = rows.loc[~rows.date.between('2020-03-01', '2020-12-01')]
        measurements = [('final', 'actual_final')]
        if realtime:
            measurements.append(('first', 'actual_first'))
        for evaluation, truth in measurements:
            sample = loss_rows.dropna(subset=[truth])
            for model in (['tree'] if realtime else ['tree', 'univariate', 'lasso']):
                if sample[model].notna().all() and len(sample):
                    ar_loss = ((sample.ar - sample[truth]) ** 2).to_numpy()
                    loss = ((sample[model] - sample[truth]) ** 2).to_numpy()
                    pvalue = hac_pvalue(loss - ar_loss, pd.DatetimeIndex(sample.date), 4)
                    records.append((target, n, method, evaluation, model, len(sample), changes,
                                    rows.bootstrap_agreement.mean(), loss.mean() / ar_loss.mean(), pvalue))
    return pd.DataFrame(records, columns=['target', 'window', 'method', 'evaluation', 'model', 'loss_months',
                                          'root_switch_rate', 'bootstrap_agreement', 'msfe_over_ar', 'dm_pvalue'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Directory holding the historical archive and 2026 CSVs')
    parser.add_argument('output', type=Path)
    parser.add_argument('--realtime', action='store_true')
    parser.add_argument('--bootstrap', type=int, default=None)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--start')
    parser.add_argument('--end', default='2026-10-01')
    args = parser.parse_args()
    draws = args.bootstrap if args.bootstrap is not None else (0 if args.realtime else 199)
    if draws < 0 or args.jobs < 1:
        parser.error('Use nonnegative bootstrap draws and at least one worker')
    args.output.mkdir(parents=True, exist_ok=True)
    final = args.data / '2026/2026-11-md.csv'
    windows = (60, 120) if args.realtime else (60, 84, 96, 120)
    start = args.start or ('1999-08-01' if args.realtime else '1985-02-01')
    dates = pd.date_range(start, args.end, freq='MS')
    mode = 'realtime' if args.realtime else 'fixed'
    columns = ['date', 'window', 'target', 'method', 'root', 'bootstrap_agreement',
               'actual_final', 'actual_first', 'tree', 'univariate', 'ar', 'lasso']
    with TemporaryDirectory(dir=args.output) as temporary:
        if args.realtime:
            combined = args.data / 'Historical_FRED-MD.zip'
            if combined.exists():
                # Preserve support for the authors' original combined local archive.
                archives = (combined,)
            else:
                # Public replication downloads the two archives from the St. Louis Fed.
                archives = tuple(args.data / name for name in
                                 ('historical_1999_2014.zip', 'historical_2015_2025.zip'))
            files = {}
            for path in archives:
                with ZipFile(path) as archive:
                    files.update(archive_vintages(archive, Path(temporary)))
            files.update({f'2026-{month:02}': args.data / f'2026/2026-{month:02}-md.csv' for month in range(1, 12)})
            files['2026-08'] = args.data / '2026/2026-rev-08-md.csv'
            jobs = [(date, files[date.strftime('%Y-%m')], final,
                     files[(date + pd.offsets.MonthBegin()).strftime('%Y-%m')], windows, draws, True) for date in dates]
        else:
            jobs = [(date, final, final, None, windows, draws, False) for date in dates]
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            rows = [row for result in executor.map(predict_month, jobs, chunksize=4) for row in result]
    data = pd.DataFrame(rows, columns=columns)
    data.to_csv(args.output / f'appendix_trees_{mode}_forecasts.csv.gz', index=False)
    summarize(data, args.realtime).to_csv(args.output / f'appendix_trees_{mode}_summary.csv', index=False)


if __name__ == '__main__':
    main()
