
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

dataset_path = BASE_DIR / "dataset" / "diabetes.csv"
results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. PREPARE FEATURES AND TARGET
# --------------------------------------------------

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Same zero-value treatment as Experiment C
for column in zero_columns:
    df[column] = df[column].replace(0, float("nan"))

X = df.drop("Outcome", axis=1)
y = df["Outcome"]


# --------------------------------------------------
# 3. USE THE BEST PARAMETERS FROM EXPERIMENT C
# --------------------------------------------------

models = {
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=1,
            min_samples_split=2,
            random_state=42
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=1,
            solver="liblinear",
            max_iter=1000
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            C=10,
            gamma="scale",
            kernel="linear"
        ))
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=15,
            p=2,
            weights="distance"
        ))
    ])
}


# --------------------------------------------------
# 4. RUN 10 DIFFERENT TRAIN-TEST SPLITS
# --------------------------------------------------

seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

all_results = []

for seed in seeds:

    print("\n" + "=" * 50)
    print("RANDOM STATE:", seed)
    print("=" * 50)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=seed,
        stratify=y
    )

    for model_name, model_template in models.items():

        # Create a fresh copy for every run
        from sklearn.base import clone
        model = clone(model_template)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        all_results.append({
            "Random State": seed,
            "Model": model_name,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-score": round(f1, 4)
        })

        print(
            model_name,
            "| Accuracy:", round(accuracy * 100, 2), "%",
            "| Precision:", round(precision, 4),
            "| Recall:", round(recall, 4),
            "| F1:", round(f1, 4)
        )


# --------------------------------------------------
# 5. SAVE RESULTS FOR EACH RUN
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

individual_path = results_dir / "day5_all_seed_results.csv"
results_df.to_csv(individual_path, index=False)


# --------------------------------------------------
# 6. CALCULATE MEAN AND STANDARD DEVIATION
# --------------------------------------------------

summary = results_df.groupby("Model").agg(
    Mean_Accuracy=("Accuracy (%)", "mean"),
    Std_Accuracy=("Accuracy (%)", "std"),
    Mean_Precision=("Precision", "mean"),
    Std_Precision=("Precision", "std"),
    Mean_Recall=("Recall", "mean"),
    Std_Recall=("Recall", "std"),
    Mean_F1=("F1-score", "mean"),
    Std_F1=("F1-score", "std")
).reset_index()

# Round values for readability
summary = summary.round(2)

summary_path = results_dir / "day5_reproducibility_summary.csv"
summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 7. DISPLAY FINAL SUMMARY
# --------------------------------------------------

print("\n\n========== DAY 5 REPRODUCIBILITY SUMMARY ==========")
print(summary.to_string(index=False))

print("\nIndividual results saved at:")
print(individual_path)

print("\nSummary saved at:")
print(summary_path)

print("\nDay 5 reproducibility testing completed!")
