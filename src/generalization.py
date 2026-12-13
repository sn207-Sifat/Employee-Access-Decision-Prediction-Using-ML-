"""Stratified group folds for previously unseen categorical identities."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .advanced import build_model
from .features import keys, cv_features
from .metrics import evaluate, summarize


def run_generalization(X, y, columns, output, base_rows=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = X[columns].reset_index(drop=True).copy()
    labels = y.to_numpy(dtype=int)
    cases = [
        ('Unseen resource', frame.RESOURCE),
        ('Unseen manager', frame.MGR_ID),
        ('Unseen role-resource pair', keys(frame, ('ROLE_TITLE', 'RESOURCE'))),
    ]
    rows = []
    for scenario, groups in cases:
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2027)
        for fold, (development, test) in enumerate(cv.split(frame, labels, groups=groups), 1):
            tr, _ = train_test_split(development, test_size=.20,
                                      stratify=labels[development], random_state=42 + fold)
            ref, testing = frame.iloc[tr], frame.iloc[test]
            if set(groups.iloc[tr]) & set(groups.iloc[test]):
                raise AssertionError(f'Group leakage in {scenario}, fold {fold}')
            model = build_model(columns)
            model.fit(cv_features(ref, ref, columns, 'relational', training=True), labels[tr])
            scores = model.predict_proba(cv_features(ref, testing, columns, 'relational'))[:, 1]
            pred = (scores >= .5).astype(int)
            truth = labels[test]
            rows.append({'Scenario': scenario, 'Fold': fold, 'Train N': len(tr),
                         **evaluate(truth, pred, scores)})
            if scenario == 'Unseen role-resource pair':
                mask = (testing.ROLE_TITLE.isin(ref.ROLE_TITLE) &
                        testing.RESOURCE.isin(ref.RESOURCE)).to_numpy()
                if mask.any():
                    rows.append({'Scenario': 'Unseen pair, both IDs known',
                                 'Fold': fold, 'Train N': len(tr),
                                 **evaluate(truth[mask], pred[mask], scores[mask])})
            print(f'Generalization: {scenario} fold {fold} complete', flush=True)
    if base_rows is not None:
        for row in base_rows:
            if row['Model'] == 'relational':
                rows.append({**row, 'Scenario': 'Random split'})
    summary = summarize(rows, 'Scenario')
    summary.to_csv(output / 'generalization.csv')
    pd.DataFrame(rows).to_csv(output / 'generalization_folds.csv', index=False)
    print(summary[['Macro F1', 'Denial Recall']].round(4).to_string())
