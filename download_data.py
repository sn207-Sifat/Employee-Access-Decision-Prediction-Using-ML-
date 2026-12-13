"""Fetch and validate the original labeled Amazon employee access data.

Kaggle is the authoritative source. The optional CatBoost-hosted copy can be
used when no Kaggle account is configured. No API credentials are stored here.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pandas as pd

from src.data import COLUMNS

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'train.csv'
COMPETITION = 'amazon-employee-access-challenge'


def validate(path):
    """Reject an unlabeled competition test file or unexpected replacement."""
    frame = pd.read_csv(path)
    if set(frame.columns) != set(COLUMNS + ['ACTION']):
        raise ValueError(f'Unexpected dataset columns: {list(frame.columns)}')
    if frame.shape != (32769, 10):
        raise ValueError(f'Unexpected shape {frame.shape}; need 32,769 rows, 10 columns')
    labels = frame.ACTION.value_counts().to_dict()
    if labels != {1: 30872, 0: 1897}:
        raise ValueError(f'Unexpected class counts: {labels}')
    if frame.isna().any().any():
        raise ValueError('The original training CSV has no missing values')
    return frame


def download_catboost(path):
    try:
        from catboost.datasets import amazon
        train, _ = amazon()
    except Exception as e:
        raise RuntimeError(
            'CatBoost could not download its data archive. '
            'Use --source kaggle after Kaggle authentication, or manually save '
            'train.csv from https://www.kaggle.com/competitions/' + COMPETITION + '/data'
        ) from e
    train.to_csv(path, index=False)


def download_kaggle(path):
    executable = shutil.which('kaggle')
    if not executable:
        raise RuntimeError('Kaggle CLI is missing. Install it using `python -m pip install kaggle` '
                           'and authenticate using `kaggle auth login`.')
    # Kaggle may return a CSV or ZIP depending on CLI/API version.
    cmd = [executable, 'competitions', 'download', COMPETITION,
           '-f', 'train.csv', '-p', str(path.parent), '--unzip']
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            'Kaggle download failed. Authenticate and accept the competition terms '
            'at https://www.kaggle.com/competitions/' + COMPETITION + '/data'
        ) from e
    if path.exists():
        return
    for candidate in [path.parent / 'train.csv.zip',
                      path.parent / (COMPETITION + '.zip')]:
        if candidate.is_file():
            with zipfile.ZipFile(candidate) as z:
                found = [n for n in z.namelist() if Path(n).name == 'train.csv']
                if found:
                    with z.open(found[0]) as source, path.open('wb') as output:
                        shutil.copyfileobj(source, output)
                    candidate.unlink()
                    return
    raise FileNotFoundError('Kaggle CLI completed but no train.csv was found in data/.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download original labeled employee-access data')
    parser.add_argument('--source', choices=['kaggle', 'catboost'], default='kaggle',
                        help='Official Kaggle file or CatBoost-hosted copy (default: kaggle)')
    parser.add_argument('--check-only', action='store_true',
                        help='Validate existing data/train.csv without downloading')
    parser.add_argument('--force', action='store_true', help='Replace the existing CSV')
    args = parser.parse_args(argv)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    downloaded = False
    if args.check_only:
        if not DATA_PATH.is_file():
            parser.error(f'Missing {DATA_PATH}. Download it first.')
    elif DATA_PATH.exists() and not args.force:
        print('Dataset already present; verifying instead of downloading.')
    else:
        downloaded = True
        # Download into the target directory; validate before declaring success.
        # On failure or invalid input, no inaccurate data should be retained.
        if args.force:
            DATA_PATH.unlink(missing_ok=True)
        try:
            if args.source == 'kaggle':
                download_kaggle(DATA_PATH)
            else:
                download_catboost(DATA_PATH)
        except Exception:
            DATA_PATH.unlink(missing_ok=True)
            raise
    try:
        validate(DATA_PATH)
    except Exception:
        if downloaded:
            # A newly downloaded invalid file must not become the next experiment's input.
            DATA_PATH.unlink(missing_ok=True)
        raise
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    print('Validated:', DATA_PATH.relative_to(ROOT))
    print('Records: 32,769 | approved: 30,872 | denied: 1,897')
    print('SHA256:', digest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
