"""Three-fold validation-selected CatBoost optimization and review analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from .features import cv_features
from .metrics import evaluate, summarize


def build_model(columns, depth=6, weight=1):
    return CatBoostClassifier(
        iterations=450, depth=depth, learning_rate=.08, cat_features=columns,
        class_weights=[weight, 1], random_seed=42, verbose=False,
        thread_count=2, allow_writing_files=False,
    )


def run_advanced(X, y, columns, output, explain=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = X[columns].reset_index(drop=True).copy()
    target = y.to_numpy(dtype=int)
    records, tuning_records, review_records = [], [], []
    chosen_models = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2027)
    thresholds = np.unique(np.r_[0, np.linspace(.05, .95, 19), .5, 1])
    grid = [(6, 1), (6, 2), (6, 4), (8, 1), (8, 2), (8, 4)]

    for fold, (development, test) in enumerate(cv.split(frame, target), 1):
        tr, val = train_test_split(development, test_size=.20,
                                   stratify=target[development], random_state=42 + fold)
        ref, validation, testing = frame.iloc[tr], frame.iloc[val], frame.iloc[test]
        y_train, y_val, y_test = target[tr], target[val], target[test]
        candidate = {}

        for mode in ['raw', 'frequency', 'relational']:
            print(f'Fold {fold}: feature ablation {mode}', flush=True)
            model = build_model(columns)
            model.fit(cv_features(ref, ref, columns, mode, training=True), y_train)
            p_val = model.predict_proba(cv_features(ref, validation, columns, mode))[:, 1]
            p_test = model.predict_proba(cv_features(ref, testing, columns, mode))[:, 1]
            records.append({'Fold': fold, 'Model': mode,
                            **evaluate(y_test, (p_test >= .5).astype(int), p_test)})
            if mode == 'relational':
                candidate[(6, 1)] = (model, p_val, p_test)

        for depth, weight in grid:
            if (depth, weight) in candidate:
                continue
            print(f'Fold {fold}: depth={depth}, denial weight={weight}', flush=True)
            model = build_model(columns, depth, weight)
            model.fit(cv_features(ref, ref, columns, 'relational', training=True), y_train)
            p_val = model.predict_proba(cv_features(ref, validation, columns, 'relational'))[:, 1]
            p_test = model.predict_proba(cv_features(ref, testing, columns, 'relational'))[:, 1]
            candidate[(depth, weight)] = (model, p_val, p_test)

        tuning = []
        for (depth, weight), (model, p_val, p_test) in candidate.items():
            for threshold in thresholds:
                tuning.append({
                    'Fold': fold, 'Depth': depth, 'Weight': weight, 'Threshold': threshold,
                    **evaluate(y_val, (p_val >= threshold).astype(int), p_val),
                })
        table = pd.DataFrame(tuning)
        tuning_records.extend(tuning)
        best = table.sort_values(['Macro F1', 'Incorrect Approvals'],
                                 ascending=[False, True]).iloc[0]
        secure_pool = table.loc[table['Incorrect Denial Rate'] <= .05]
        if secure_pool.empty:
            raise ValueError('No feasible configuration for the <=5% false-denial constraint.')
        secure = secure_pool.sort_values(['Incorrect Approvals', 'Macro F1'],
                                         ascending=[True, False]).iloc[0]
        for name, choice in [('Optimized macro F1', best), ('Security-aware', secure)]:
            key = (int(choice.Depth), int(choice.Weight))
            model, p_val, p_test = candidate[key]
            threshold = float(choice.Threshold)
            pred = (p_test >= threshold).astype(int)
            records.append({
                'Fold': fold, 'Model': name, 'Depth': key[0], 'Weight': key[1],
                'Threshold': threshold, **evaluate(y_test, pred, p_test),
            })
            if name == 'Optimized macro F1':
                chosen_models.append((model, ref, testing, y_test, pred, p_test))
            if name == 'Security-aware':
                distance_val = np.abs(p_val - threshold)
                distance_test = np.abs(p_test - threshold)
                for budget in [0, .05, .10, .20]:
                    count = int(budget * len(distance_val))
                    width = np.sort(distance_val)[count] if count else 0
                    review = distance_test < width
                    review_records.append({
                        'Fold': fold, 'Budget': budget, 'N': len(y_test),
                        'Reviewed': int(review.sum()),
                        'Incorrect Approvals': int(((y_test == 0) & (pred == 1) & ~review).sum()),
                        'Incorrect Denials': int(((y_test == 1) & (pred == 0) & ~review).sum()),
                        'Correct Automatic': int(((y_test == pred) & ~review).sum()),
                    })
        print(f'Fold {fold} complete', flush=True)

    summary = summarize(records, 'Model')
    summary.to_csv(output / 'advanced_model_comparison.csv')
    pd.DataFrame(records).to_csv(output / 'fold_metrics.csv', index=False)
    pd.DataFrame(tuning_records).to_csv(output / 'validation_search.csv', index=False)
    review = pd.DataFrame(review_records).groupby('Budget').sum()
    review['Review Rate'] = review.Reviewed / review.N
    review['Automatic Accuracy'] = review['Correct Automatic'] / (review.N - review.Reviewed)
    review['Approval Error Reduction'] = (1 - review['Incorrect Approvals'] /
                                           review.loc[0., 'Incorrect Approvals'])
    review.to_csv(output / 'review_budgets.csv')
    print(summary[['Macro F1', 'Denial F1', 'Incorrect Approvals']].round(4).to_string())
    if explain:
        from .explain import run_shap
        run_shap(*chosen_models[0], columns=columns, output=output)
    return records
