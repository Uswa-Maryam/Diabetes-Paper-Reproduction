"""Experiment E: improve what matters for screening - recall of the diabetic class.

Accuracy is capped around 76-77% on this dataset, but the models miss 30-50%
of diabetic patients (low recall). Two standard, leakage-free remedies:
  1. class_weight="balanced"
  2. choosing the decision threshold from out-of-fold predictions on the
     TRAINING set (maximise F1), then applying it once to the test set.
Evaluated with repeated stratified CV (threshold chosen inside each training
fold) so the numbers are not tied to one lucky split.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS_DIR, SEED, load_data

X, y = load_data(clean=True)
imp = lambda: ("imputer", SimpleImputer(strategy="median"))
sc = lambda: ("scaler", StandardScaler())

variants = {
    "Logistic Regression | default": (Pipeline([imp(), sc(), ("m", LogisticRegression(C=0.1, max_iter=2000))]), False),
    "Logistic Regression | balanced": (Pipeline([imp(), sc(), ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))]), False),
    "Logistic Regression | tuned threshold": (Pipeline([imp(), sc(), ("m", LogisticRegression(C=0.1, max_iter=2000))]), True),
    "Gradient Boosting | default": (Pipeline([imp(), ("m", GradientBoostingClassifier(learning_rate=0.05, n_estimators=100, max_depth=3, random_state=SEED))]), False),
    "Gradient Boosting | tuned threshold": (Pipeline([imp(), ("m", GradientBoostingClassifier(learning_rate=0.05, n_estimators=100, max_depth=3, random_state=SEED))]), True),
    "SVM (linear) | default": (Pipeline([imp(), sc(), ("m", SVC(kernel="linear", C=1))]), False),
    "SVM (linear) | balanced": (Pipeline([imp(), sc(), ("m", SVC(kernel="linear", C=1, class_weight="balanced"))]), False),
}


def positive_score(model, data):
    return model.predict_proba(data)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(data)


def best_threshold(model, Xtr, ytr):
    """Threshold maximising F1 on out-of-fold training predictions."""
    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    oof = cross_val_predict(clone(model), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method=method)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    cands = np.unique(np.quantile(oof, np.linspace(0.2, 0.8, 61)))
    return max(cands, key=lambda t: f1_score(ytr, oof >= t))


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
rows = []
for label, (model, tune_thr) in variants.items():
    acc, pre, rec, f1 = [], [], [], []
    for tr, te in cv.split(X, y):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        m = clone(model).fit(Xtr, ytr)
        if tune_thr:
            thr = best_threshold(model, Xtr, ytr)
            pred = (positive_score(m, Xte) >= thr).astype(int)
        else:
            pred = m.predict(Xte)
        acc.append(accuracy_score(yte, pred)); pre.append(precision_score(yte, pred, zero_division=0))
        rec.append(recall_score(yte, pred)); f1.append(f1_score(yte, pred))
    name, setup = [t.strip() for t in label.split("|")]
    rows.append({"Model": name, "Setup": setup,
                 "Accuracy": round(np.mean(acc) * 100, 2), "Precision": round(np.mean(pre) * 100, 2),
                 "Recall": round(np.mean(rec) * 100, 2), "F1-score": round(np.mean(f1) * 100, 2),
                 "Recall std": round(np.std(rec) * 100, 2)})

out = pd.DataFrame(rows)
out.to_csv(RESULTS_DIR / "experiment_e_recall.csv", index=False)
print(out.to_string(index=False))
