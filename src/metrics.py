"""Classification metrics in approval/denial label order."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)


def evaluate(truth, predictions, approval_probability):
    """ACTION=0 is denial; ACTION=1 is approval."""
    y = np.asarray(truth).astype(int)
    p = np.asarray(predictions).astype(int)
    score = np.asarray(approval_probability, dtype=float)
    tn, fa, fd, ta = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        'Accuracy': accuracy_score(y, p),
        'Macro Precision': precision_score(y, p, average='macro', zero_division=0),
        'Macro Recall': recall_score(y, p, average='macro', zero_division=0),
        'Macro F1': f1_score(y, p, average='macro', zero_division=0),
        'Denial Precision': precision_score(y, p, pos_label=0, zero_division=0),
        'Denial Recall': recall_score(y, p, pos_label=0, zero_division=0),
        'Denial F1': f1_score(y, p, pos_label=0, zero_division=0),
        'ROC-AUC': roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan,
        'Incorrect Approvals': int(fa),
        'Incorrect Denials': int(fd),
        'Incorrect Denial Rate': fd / (fd + ta) if (fd + ta) else np.nan,
        'N': len(y),
        'Denials': int(tn + fa),
    }


def summarize(rows, group_by):
    data = pd.DataFrame(rows)
    averaged = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1',
                'Denial Precision', 'Denial Recall', 'Denial F1',
                'ROC-AUC', 'Incorrect Denial Rate']
    summed = ['Incorrect Approvals', 'Incorrect Denials', 'N', 'Denials']
    groups = data.groupby(group_by, sort=False)
    return (groups[averaged].mean()
            .join(groups['Macro F1'].std().rename('Macro F1 SD'))
            .join(groups[summed].sum()))
