"""Exploratory data analysis: plots and the processed dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "Results"
RESULTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(BASE_DIR / "Dataset" / "diabetes.csv")


def save(name):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / name, dpi=100)
    plt.close()


plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
save("correlation_heatmap.png")

plt.figure(figsize=(13, 7))
df.drop(columns="Outcome").boxplot(rot=45)
plt.title("Boxplots of Diabetes Dataset Features")
plt.ylabel("Feature Values")
save("boxplots.png")

plt.figure(figsize=(6, 4))
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
plt.ylabel("Number of Patients")
save("outcome_distribution.png")

# Zeros in these columns are missing measurements. They are left blank here;
# imputation happens inside each model pipeline, fitted on training data only.
zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
processed = df.copy()
processed[zero_columns] = processed[zero_columns].replace(0, np.nan)
processed.to_csv(RESULTS_DIR / "processed_diabetes.csv", index=False)

print("Missing values after processing:")
print(processed[zero_columns].isna().sum())
