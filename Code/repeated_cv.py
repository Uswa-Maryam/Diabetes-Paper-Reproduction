"""Main, honest performance estimate: repeated stratified cross-validation.

A single 75/25 split has a standard error of about 3 points on 192 test
patients, which is bigger than the differences between the models. Here every
model is scored on the same 5-fold x 3-repeat folds (15 folds), and the tuned models are
evaluated with NESTED CV (grid search runs only on each fold's training part),
so there is no tuning leakage. Models are then compared with the
Nadeau-Bengio corrected paired t-test (valid for overlapping CV folds).
"""

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score)
from sklearn.pipeline import Pipeline

from common import RESULTS_DIR, SEED, load_data, pipelines, raw_models, search_spaces

X_raw, y = load_data(clean=False)
X_clean, _ = load_data(clean=True)

N_FOLDS, N_REPEATS = 5, 3
outer = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

scores = {}   # label -> array of N_FOLDS*N_REPEATS fold accuracies (percent)


def run(label, estimator, data):
    s = cross_val_score(estimator, data, y, cv=outer, scoring="accuracy", n_jobs=-1) * 100
    scores[label] = s
    print(f"{label:45s} {s.mean():.2f} +/- {s.std():.2f}")


print("Repeated 5-fold CV, 3 repeats (15 folds)\n")
for name, model in raw_models().items():
    run(f"{name} | paper-style (raw, default)", model, X_raw)
for name, model in pipelines().items():
    run(f"{name} | preprocessed, default", model, X_clean)
run("Random Forest | preprocessed, default",
    Pipeline([("imputer", SimpleImputer(strategy="median")),
              ("model", RandomForestClassifier(500, min_samples_leaf=3, random_state=SEED))]), X_clean)
for name, (pipe, grid) in search_spaces().items():
    search = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=-1)
    run(f"{name} | tuned (nested CV)", search, X_clean)

# ---- summary table ---------------------------------------------------------
rows = []
for label, s in scores.items():
    model, setup = [t.strip() for t in label.split("|")]
    rows.append({"Model": model, "Setup": setup, "Mean Accuracy": round(s.mean(), 2),
                 "Std (across folds)": round(s.std(ddof=1), 2),
                 "95% CI of mean (corrected)": round(
                     stats.t.ppf(0.975, len(s) - 1) * np.sqrt((1 / len(s) + 1 / 4) * s.var(ddof=1)), 2)})
summary = pd.DataFrame(rows)
summary.to_csv(RESULTS_DIR / "repeated_cv_summary.csv", index=False)
pd.DataFrame(scores).to_csv(RESULTS_DIR / "repeated_cv_fold_scores.csv", index=False)
print("\n", summary.to_string(index=False))


# ---- Nadeau-Bengio corrected paired t-test ----------------------------------
def corrected_ttest(a, b, test_train_ratio=1 / 4):
    d = a - b
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + test_train_ratio) * var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


tests = []
for setup in ["paper-style (raw, default)", "preprocessed, default", "tuned (nested CV)"]:
    labels = [l for l in scores if l.endswith("| " + setup)]
    for la, lb in itertools.combinations(labels, 2):
        t, p = corrected_ttest(scores[la], scores[lb])
        tests.append({"Setup": setup, "Model A": la.split(" |")[0], "Model B": lb.split(" |")[0],
                      "Mean diff A-B (pp)": round((scores[la] - scores[lb]).mean(), 2),
                      "t": round(t, 2), "p-value": round(p, 3), "Significant (p<0.05)": p < 0.05})
tests = pd.DataFrame(tests)
tests.to_csv(RESULTS_DIR / "repeated_cv_paired_tests.csv", index=False)
print("\nPaired corrected t-tests:\n", tests.to_string(index=False))

# ---- plot ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
order = ["Gradient Boosting", "Logistic Regression", "SVM", "KNN"]
setups = ["paper-style (raw, default)", "preprocessed, default", "tuned (nested CV)"]
w = 0.26
for i, setup in enumerate(setups):
    sub = summary[summary.Setup == setup].set_index("Model").reindex(order)
    ax.bar(np.arange(4) + (i - 1) * w, sub["Mean Accuracy"], w, yerr=sub["Std (across folds)"],
           capsize=3, label=setup)
ax.axhline(81.25, color="k", ls="--", label="Paper's best (81.25%)")
ax.set_xticks(range(4)); ax.set_xticklabels(order)
ax.set_ylim(60, 85); ax.set_ylabel("Accuracy (%)")
ax.set_title("Repeated 5x3-fold CV accuracy (error bars = std across folds)")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "repeated_cv_accuracy.png", dpi=110)
