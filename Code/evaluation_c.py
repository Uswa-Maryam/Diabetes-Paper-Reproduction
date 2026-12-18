"""Day 4: detailed evaluation of the tuned models (Experiment C) + paper comparison.

Uses the shared stratified split and the best parameters saved by
experiment_c.py (nothing is hard-coded). All metrics are in percent.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from common import PAPER_RESULTS, RESULTS_DIR, load_data, split, tuned_models
from metrics import extra_metrics

X, y = load_data(clean=True)
X_train, X_test, y_train, y_test = split(X, y)
print("Training records:", len(X_train), "| Testing records:", len(X_test))

rows, reports = [], []
for name, model in tuned_models().items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({"Model": name,
                 "Accuracy": round(accuracy_score(y_test, pred) * 100, 2),
                 **extra_metrics(y_test, pred)})
    reports.append(f"\n{name}\n{'-' * 40}\n" + classification_report(
        y_test, pred, target_names=["No Diabetes", "Diabetes"], zero_division=0) + "\n")

    disp = ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                                  display_labels=["No Diabetes", "Diabetes"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} - Experiment C (tuned)")
    plt.savefig(RESULTS_DIR / f"day4_{name.lower().replace(' ', '_')}_confusion_matrix.png",
                bbox_inches="tight")
    plt.close()

results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / "day4_evaluation_metrics.csv", index=False)
(RESULTS_DIR / "day4_classification_reports.txt").write_text("\n".join(reports), encoding="utf-8")

comparison = results.merge(PAPER_RESULTS, on="Model")
comparison["Accuracy Difference (pp)"] = (comparison["Accuracy"] - comparison["Paper Accuracy"]).round(2)
comparison.to_csv(RESULTS_DIR / "day4_paper_comparison.csv", index=False)

print(results.to_string(index=False))
print("\nComparison with the paper (percent):")
print(comparison[["Model", "Accuracy", "Paper Accuracy", "Accuracy Difference (pp)"]].to_string(index=False))
