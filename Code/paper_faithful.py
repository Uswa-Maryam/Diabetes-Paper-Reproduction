"""Re-create the paper's setup as literally as its text allows, then show how
fragile its headline number is.

Part 1  Paper-faithful run: raw data (zeros untouched), default models, plain
        random 75/25 split, no scaling, no tuning. random_state=0 is the split
        whose test set has 62 positives, which is what the paper's Table 1
        implies (recall 0.629 = 39/62).
Part 2  The same protocol over 300 random splits -> how often is >= 80% reached?
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from common import PAPER_RESULTS, RESULTS_DIR, load_data, raw_models, split
from metrics import extra_metrics

X, y = load_data(clean=False)           # paper never mentions treating zeros

# ---- Part 1 -------------------------------------------------------------
X_train, X_test, y_train, y_test = split(X, y, seed=0, stratify=False)
print("Test set positives:", int(y_test.sum()), "of", len(y_test), "(paper implies 62 of 192)")
rows = []
for name, model in raw_models(seed=0).items():
    pred = model.fit(X_train, y_train).predict(X_test)
    rows.append({"Model": name, "Accuracy": round(accuracy_score(y_test, pred) * 100, 2),
                 **extra_metrics(y_test, pred)})
res = pd.DataFrame(rows).merge(PAPER_RESULTS, on="Model")
res["Accuracy Difference (pp)"] = (res["Accuracy"] - res["Paper Accuracy"]).round(2)
res.to_csv(RESULTS_DIR / "paper_faithful_seed0.csv", index=False)
print(res[["Model", "Accuracy", "Paper Accuracy", "Accuracy Difference (pp)",
           "Recall", "Paper Recall"]].to_string(index=False))

# ---- Part 2 -------------------------------------------------------------
records = []
for seed in range(300):
    Xa, Xb, ya, yb = split(X, y, seed=seed, stratify=False)
    for name, model in raw_models(seed=0).items():
        records.append({"Seed": seed, "Model": name,
                        "Accuracy": accuracy_score(yb, model.fit(Xa, ya).predict(Xb)) * 100})
dist = pd.DataFrame(records)
dist.to_csv(RESULTS_DIR / "paper_faithful_300_splits.csv", index=False)

summary = dist.groupby("Model")["Accuracy"].agg(
    Mean="mean", Std="std", Min="min", Max="max",
    Share_ge_80=lambda a: (a >= 80.2).mean() * 100).round(2).reset_index()
summary.to_csv(RESULTS_DIR / "paper_faithful_split_spread_summary.csv", index=False)
print("\nAccuracy over 300 random splits (Share_ge_80 = % of splits reaching >= 80.2%):")
print(summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
for name, g in dist.groupby("Model"):
    ax.hist(g["Accuracy"], bins=25, alpha=0.5, label=name)
ax.axvline(81.25, color="k", ls="--", label="Paper's best (81.25%)")
ax.set_xlabel("Test accuracy (%)")
ax.set_ylabel("Number of random splits")
ax.set_title("Same models, 300 different train/test splits")
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "paper_split_spread.png", dpi=110)
