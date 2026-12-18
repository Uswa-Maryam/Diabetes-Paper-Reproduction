
# ==========================================
# EXPERIMENT B: IMPROVED PREPROCESSING
# Diabetes Prediction - Four ML Algorithms
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score

from metrics import extra_metrics


# 1. Project folders
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "Dataset" / "diabetes.csv"
RESULTS_DIR = BASE_DIR / "Results"

RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded:", df.shape)


# 3. Separate features and target
X = df.drop("Outcome", axis=1).copy()
y = df["Outcome"].copy()


# 4. Identify columns where zero can mean missing measurement
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Replace zero with NaN in these columns
for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)


# 5. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# 6. Create preprocessing and models
models = {

    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(random_state=42))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])
}


# 7. Train and evaluate models
results = []

for model_name, model in models.items():

    print("\n------------------------------")
    print("Model:", model_name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy * 100, 2),
        **extra_metrics(y_test, y_pred)
    })


# 8. Display results
results_df = pd.DataFrame(results)

print("\n========== EXPERIMENT B RESULTS ==========")
print(results_df.to_string(index=False))


# 9. Save results separately
results_df.to_csv(
    RESULTS_DIR / "experiment_b_accuracy.csv",
    index=False
)

print("\nExperiment B results saved successfully.")
