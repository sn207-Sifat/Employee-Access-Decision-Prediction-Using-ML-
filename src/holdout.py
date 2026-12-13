"""Original 64/16/20 stratified holdout; nine comparison configurations."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import remove_redundant_code
from .features import holdout_features, numeric_ids
from .metrics import evaluate

SEED = 42


def run_holdout(X, y, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=SEED,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=.20, stratify=y_dev, random_state=SEED,
    )
    columns = remove_redundant_code(X_train)
    frequency = [name + '_count' for name in columns]
    counts = {col: X_train[col].value_counts().to_dict() for col in columns}

    def encoded(model, scale=False):
        ct = ColumnTransformer([
            ('categorical', OneHotEncoder(handle_unknown='ignore'), columns),
            ('counts', StandardScaler() if scale else 'passthrough', frequency),
        ], sparse_threshold=1.0)
        return Pipeline([('encode', ct), ('model', model)])

    def forest():
        return RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=2)

    def catboost(weighted=False):
        kw = {'class_weights': [float((y_train == 1).sum() / (y_train == 0).sum()), 1.]}
        return CatBoostClassifier(
            iterations=450, depth=6, learning_rate=.08, random_seed=SEED,
            cat_features=columns, verbose=False, thread_count=2,
            allow_writing_files=False, **(kw if weighted else {}),
        )

    specs = {
        'Always approve': (DummyClassifier(strategy='most_frequent'), 'raw'),
        'RF (raw IDs)': (forest(), 'raw'),
        'RF (raw + frequency)': (forest(), 'raw_freq'),
        'Logistic Regression': (
            encoded(LogisticRegression(max_iter=1000, random_state=SEED), True), 'freq',
        ),
        'Random Forest (one-hot)': (encoded(forest()), 'freq'),
        'XGBoost': (
            encoded(XGBClassifier(n_estimators=250, max_depth=5, learning_rate=.1,
                                  random_state=SEED, n_jobs=2, eval_metric='logloss',
                                  tree_method='hist')), 'freq',
        ),
        'CatBoost': (catboost(), 'cat'),
        'CatBoost + frequency': (catboost(), 'freq'),
        'CatBoost + frequency + weights': (catboost(True), 'freq'),
    }

    def transform(frame, mode):
        if mode in ('raw', 'raw_freq'):
            return numeric_ids(holdout_features(X_train, frame, columns, mode == 'raw_freq'))
        return holdout_features(X_train, frame, columns, mode == 'freq')

    def measure(model, mode, frame, truth):
        data = transform(frame, mode)
        predicted = np.asarray(model.predict(data)).reshape(-1).astype(int)
        approval = model.predict_proba(data)[:, list(model.classes_).index(1)]
        return evaluate(truth, predicted, approval), predicted, approval

    validation = {}
    fitted = {}
    for label, (model, mode) in specs.items():
        print('Holdout:', label, flush=True)
        model.fit(transform(X_train, mode), y_train)
        fitted[label] = (model, mode)
        validation[label] = measure(model, mode, X_val, y_val)[0]

    validation_frame = pd.DataFrame(validation).T.sort_values('Macro F1', ascending=False)
    validation_frame.to_csv(output / 'validation_metrics.csv')
    chosen = validation_frame.index[0]

    rows = {}
    predictions = {}
    scores = {}
    for label, (model, mode) in fitted.items():
        rows[label], predictions[label], scores[label] = measure(model, mode, X_test, y_test)
    result = pd.DataFrame(rows).T.loc[validation_frame.index]
    result.to_csv(output / 'test_metrics.csv')

    approval = scores[chosen]
    recommend = np.where(approval >= .80, 'Recommend approval',
                         np.where(approval <= .20, 'Recommend denial', 'Manual review'))
    decisions = pd.crosstab(
        pd.Series(y_test.to_numpy(), name='Actual ACTION'),
        pd.Series(recommend, name='Recommendation'),
    ).reindex(index=[0, 1], columns=['Recommend denial', 'Manual review',
                                     'Recommend approval'], fill_value=0)
    decisions.to_csv(output / 'review_table.csv')
    selected_model, selected_mode = fitted[chosen]
    joblib.dump({
        'model': selected_model, 'mode': selected_mode, 'name': chosen,
        'columns': columns, 'frequency_maps': counts,
        'review_thresholds': (.20, .80),
    }, output / 'access_model.joblib')
    pd.DataFrame({
        'row_index': X_test.index, 'actual': y_test.to_numpy(),
        'prediction': predictions[chosen], 'approval_score': approval,
        'recommendation': recommend,
    }).to_csv(output / 'heldout_predictions.csv', index=False)
    print('Validation-selected:', chosen)
    print(result[['Accuracy', 'Macro F1', 'Denial F1']].round(4).to_string())
    return columns
