"""Load the public Amazon Employee Access Challenge dataset."""
from pathlib import Path

import pandas as pd

COLUMNS = [
    'RESOURCE', 'MGR_ID', 'ROLE_ROLLUP_1', 'ROLE_ROLLUP_2',
    'ROLE_DEPTNAME', 'ROLE_TITLE', 'ROLE_FAMILY_DESC',
    'ROLE_FAMILY', 'ROLE_CODE',
]


def load_requests(path=None):
    if path is not None:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f'Dataset not found: {source}')
        frame = pd.read_csv(source)
    elif Path('data/train.csv').is_file():
        frame = pd.read_csv('data/train.csv')
    else:
        try:
            from catboost.datasets import amazon
            frame, _ = amazon()
        except Exception as exc:
            raise RuntimeError(
                'Could not fetch Amazon data. Download train.csv from the '
                'Amazon Employee Access Challenge and use --data data/train.csv.'
            ) from exc

    frame.columns = frame.columns.str.upper()
    required = COLUMNS + ['ACTION']
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f'Dataset is missing columns: {missing}')
    frame = frame[required].copy()
    frame['ACTION'] = pd.to_numeric(frame['ACTION'], errors='raise').astype(int)
    if len(frame) != 32769 or set(frame.ACTION.unique()) != {0, 1}:
        raise ValueError('Expected original Amazon training set: 32,769 rows, binary ACTION.')
    if frame.duplicated(subset=COLUMNS).any():
        raise ValueError('Duplicate feature rows found; expected the original dataset.')
    features = frame[COLUMNS].astype('string').fillna('__MISSING__').astype(str)
    return features, frame['ACTION']


def remove_redundant_code(train_frame, columns=None):
    """Match the original holdout's one-to-one ROLE_CODE elimination rule."""
    cols = list(COLUMNS if columns is None else columns)
    if ('ROLE_CODE' in cols and 'ROLE_TITLE' in cols
            and train_frame.groupby('ROLE_TITLE')['ROLE_CODE'].nunique().max() == 1
            and train_frame.groupby('ROLE_CODE')['ROLE_TITLE'].nunique().max() == 1):
        cols.remove('ROLE_CODE')
    return cols
