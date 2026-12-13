"""Global SHAP attribution for the first optimized outer-fold model."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool

from .features import cv_features


def run_shap(model, ref, testing, truth, pred, score, *, columns, output):
    output = Path(output)
    z = cv_features(ref, testing, columns, 'relational')
    sample = z.sample(n=min(500, len(z)), random_state=42)
    values = model.get_feature_importance(Pool(sample, cat_features=columns),
                                          type='ShapValues')
    importance = pd.Series(np.abs(values[:, :-1]).mean(axis=0),
                           index=z.columns).sort_values(ascending=False)
    importance.to_frame('Mean absolute SHAP').to_csv(output / 'shap_importance.csv')
    for actual, predicted, name in [(0, 0, 'correct_denial'), (0, 1, 'incorrect_approval'),
                                    (1, 0, 'incorrect_denial'), (1, 1, 'correct_approval')]:
        matches = np.flatnonzero((truth == actual) & (pred == predicted))
        if not matches.size:
            continue
        sv = model.get_feature_importance(Pool(z.iloc[[matches[0]]], cat_features=columns),
                                          type='ShapValues')[0]
        pd.Series(sv[:-1], index=z.columns).to_csv(output / f'shap_{name}.csv')
