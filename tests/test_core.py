import numpy as np
import pandas as pd
from src.data import COLUMNS, remove_redundant_code
from src.features import cv_features, holdout_features
from src.metrics import evaluate, summarize


def sample_frame():
    return pd.DataFrame({
        column: ['10', '10', '20', '30', '40']
        for column in COLUMNS
    })


def test_cv_counts_use_training_only():
    x = sample_frame()
    result = cv_features(x.iloc[:3], x.iloc[:3], COLUMNS, 'frequency', training=True)
    assert result.RESOURCE_count.tolist() == [1.0, 1.0, 0.0]
    test = cv_features(x.iloc[:3], x.iloc[3:], COLUMNS, 'frequency')
    assert test.RESOURCE_count.tolist() == [0.0, 0.0]


def test_cv_pair_counts_do_not_leak_test():
    ref = sample_frame().iloc[:3]
    test = sample_frame().iloc[3:]
    z = cv_features(ref, test, COLUMNS, 'relational')
    assert 'RESOURCE_ROLE_DEPTNAME_count' in z.columns
    assert z.RESOURCE_ROLE_DEPTNAME_count.tolist() == [0.0, 0.0]


def test_holdout_frequency_unknown_zero():
    x = sample_frame()
    z = holdout_features(x.iloc[:3], x.iloc[3:], COLUMNS, True)
    assert z.RESOURCE_count.tolist() == [0.0, 0.0]


def test_label_orientation_and_error_types():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 0, 1])
    values = evaluate(y, pred, [0.1, 0.8, 0.3, 0.9])
    assert values['Incorrect Approvals'] == 1
    assert values['Incorrect Denials'] == 1
    assert values['Denial Precision'] == .5
    assert values['Denial Recall'] == .5
    assert values['Denial F1'] == .5
    assert values['N'] == 4


def test_feature_redundancy_rule():
    x = sample_frame()
    assert 'ROLE_CODE' not in remove_redundant_code(x)
    x.loc[0, 'ROLE_CODE'] = '999'
    assert 'ROLE_CODE' in remove_redundant_code(x)


def test_summary_aggregates_counts_and_averages_scores():
    a = evaluate(np.array([0, 1]), np.array([0, 1]), [0.1, 0.9])
    b = evaluate(np.array([0, 1]), np.array([1, 1]), [0.8, 0.9])
    result = summarize([{'Model': 'A', **a}, {'Model': 'A', **b}], 'Model')
    assert result.loc['A', 'N'] == 4
    assert result.loc['A', 'Incorrect Approvals'] == 1
    assert result.loc['A', 'Macro F1'] < 1
