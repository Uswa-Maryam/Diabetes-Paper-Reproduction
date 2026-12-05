"""Evaluation metrics shared by all experiments."""

from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def extra_metrics(y_true, y_pred):
    """Precision, recall, F1 (percent) and confusion matrix counts for the diabetic class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Precision": round(precision_score(y_true, y_pred) * 100, 2),
        "Recall": round(recall_score(y_true, y_pred) * 100, 2),
        "F1-score": round(f1_score(y_true, y_pred) * 100, 2),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
