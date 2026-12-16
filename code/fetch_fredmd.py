"""Fetch the fixed 2026 FRED-MD vintages and optional historical archives.

Data are obtained directly from the Federal Reserve Bank of St. Louis.
The 2026 files and 2015-2025 archive are verified against recorded SHA-256 values.
"""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile


DATA = Path(__file__).resolve().parents[1] / 'data' / 'fred-md'
HISTORICAL = (
    ('historical_1999_2014.zip',
     'https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical_fred-md.zip',
     None, ('1999-08.csv', '2014-12.csv')),
    ('historical_2015_2025.zip',
     'https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/historical-vintages-of-fred-md-2015-01-to-2025-12.zip',
     '7cf486e5f7fe6142fa47f78dedbb290111cfdd0ff6ac2273400110103271e41e',
     ('2015-01.csv', 'FRED-MD_2025m12.csv')),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_archive(path, required):
    with ZipFile(path) as archive:
        names = {Path(name).name for name in archive.namelist()}
        missing = set(required) - names
        if missing:
            raise ValueError(f'{path.name}: missing vintage(s): {sorted(missing)}')
        bad = archive.testzip()
        if bad:
            raise ValueError(f'{path.name}: invalid ZIP member {bad}')


def fetch(path, url, expected=None, required=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if expected and sha256(path) != expected:
                raise ValueError('checksum mismatch')
            if required:
                check_archive(path, required)
            print(f'Already verified: {path.relative_to(DATA)}', flush=True)
            return
        except (ValueError, OSError):
            print(f'Replacing invalid local file: {path.name}', flush=True)
    print(f'Downloading {path.name}', flush=True)
    temp = None
    try:
        request = Request(url, headers={'User-Agent': 'FRED-MD academic replication'})
        with urlopen(request, timeout=120) as source, NamedTemporaryFile(
                dir=path.parent, prefix='.fredmd-', delete=False) as out:
            temp = Path(out.name)
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                out.write(chunk)
        if expected and sha256(temp) != expected:
            raise ValueError(f'{path.name}: SHA-256 differs from the replication manifest')
        if required:
            check_archive(temp, required)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', action='store_true',
                        help='also obtain the two historical archives needed for Table 8')
    args = parser.parse_args()
    with (DATA / 'sources_2026.csv').open(newline='') as manifest:
        for entry in csv.DictReader(manifest):
            fetch(DATA / '2026' / entry['file'], entry['source_url'], entry['sha256'])
    if args.historical:
        for name, url, digest, required in HISTORICAL:
            fetch(DATA / name, url, digest, required)


if __name__ == '__main__':
    main()
