"""Day 5: stability over 10 different stratified splits (seeds 1-10).

CAVEAT: the tuned parameters come from Experiment C, which was tuned on the
seed-42 training set. Test sets of other seeds overlap that training data, so
these numbers are slightly optimistic. The leakage-free estimate is the nested
cross-validation in repeated_cv.py. This script shows split-to-split spread.
"""

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score

from common import RESULTS_DIR, load_data, split, tuned_models
from metrics import extra_metrics

X, y = load_data(clean=True)
templates = tuned_models()

rows = []
for seed in range(1, 11):
    X_train, X_test, y_train, y_test = split(X, y, seed=seed)
    for name, template in templates.items():
        model = clone(template).fit(X_train, y_train)
        pred = model.predict(X_test)
        m = extra_metrics(y_test, pred)
        rows.append({"Random State": seed, "Model": name,
                     "Accuracy": round(accuracy_score(y_test, pred) * 100, 2),
                     "Precision": m["Precision"], "Recall": m["Recall"], "F1-score": m["F1-score"]})

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "day5_all_seed_results.csv", index=False)

summary = results.groupby("Model").agg(
    Mean_Accuracy=("Accuracy", "mean"), Std_Accuracy=("Accuracy", "std"),
    Mean_Precision=("Precision", "mean"), Std_Precision=("Precision", "std"),
    Mean_Recall=("Recall", "mean"), Std_Recall=("Recall", "std"),
    Mean_F1=("F1-score", "mean"), Std_F1=("F1-score", "std"),
).reset_index().round(2)
summary.to_csv(RESULTS_DIR / "day5_reproducibility_summary.csv", index=False)
print(summary.to_string(index=False))
