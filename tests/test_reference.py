from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1] / 'results/reference'


def test_holdout_reference_is_consistent_with_confusion_counts():
    t = pd.read_csv(BASE / 'holdout.csv', index_col=0)
    normal = t.loc['CatBoost + frequency']
    weighted = t.loc['CatBoost + frequency + weights']
    assert normal['Incorrect Approvals'] == 259
    assert weighted['Incorrect Approvals'] == 134
    np.testing.assert_allclose(normal['Denial Recall'], 120 / 379, atol=.0001)
    np.testing.assert_allclose(weighted['Denial Recall'], 245 / 379, atol=.0001)
    assert weighted['Denial Recall'] > normal['Denial Recall']
    assert weighted['Accuracy'] < normal['Accuracy']


def test_three_fold_reference_evaluation_population():
    t = pd.read_csv(BASE / 'advanced.csv', index_col=0)
    assert (t['N'] == 32769).all()
    assert (t['Denials'] == 1897).all()
    assert t.loc['Optimized macro F1', 'Macro F1'] > t.loc['relational', 'Macro F1']
    assert t.loc['Optimized macro F1', 'Denial F1'] < .6


def test_review_metrics_are_automatic_only():
    t = pd.read_csv(BASE / 'review.csv', index_col=0)
    assert (t['Reviewed'] >= 0).all()
    assert t.loc[0.0, 'Reviewed'] == 0
    assert (t['Review Rate'].between(0, 1)).all()
    assert (t['Correct Automatic'] + t['Incorrect Approvals'] +
            t['Incorrect Denials'] + t['Reviewed'] == t['N']).all()
