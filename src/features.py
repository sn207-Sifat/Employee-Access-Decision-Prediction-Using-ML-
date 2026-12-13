"""Categorical representations and training-only frequency features."""
import numpy as np
import pandas as pd

PAIRS = [
    ('RESOURCE', 'ROLE_DEPTNAME'),
    ('RESOURCE', 'ROLE_TITLE'),
    ('RESOURCE', 'MGR_ID'),
    ('RESOURCE', 'ROLE_FAMILY'),
]


def keys(frame, names):
    key = frame[names[0]].astype(str)
    for name in names[1:]:
        key = key + '|' + frame[name].astype(str)
    return key


def holdout_features(reference, frame, columns, with_frequency=False):
    result = frame[columns].copy()
    if with_frequency:
        for column in columns:
            counts = reference[column].value_counts()
            result[column + '_count'] = (
                frame[column].map(counts).fillna(0).astype(float)
            )
    return result


def numeric_ids(frame):
    return frame.apply(pd.to_numeric, errors='coerce').fillna(-1)


def cv_features(reference, frame, columns, mode, training=False):
    """Identical train-reference / leave-one-out counting as the notebook."""
    if mode not in {'raw', 'frequency', 'relational'}:
        raise ValueError(f'Unknown feature mode: {mode}')
    result = frame.copy()
    names = [] if mode == 'raw' else [(col,) for col in columns]
    if mode == 'relational':
        names += PAIRS
    for group in names:
        counts = keys(reference, group).value_counts()
        values = keys(frame, group).map(counts).fillna(0)
        if training:
            values = values - 1
        result['_'.join(group) + '_count'] = values.clip(lower=0).astype(float)
    return result
