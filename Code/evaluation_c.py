
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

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
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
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
# 2. PREPROCESSING
# --------------------------------------------------

# In Experiment C, zero values in these columns
# were treated as missing values.

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    df[column] = df[column].replace(0, float("nan"))

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Same stratified split used in Experiment C
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 3. DEFINE THE EXPERIMENT C MODELS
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
# 4. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

all_results = []
all_reports = []

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Model:", model_name)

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

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    all_results.append({
        "Model": model_name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4)
    })

    report = classification_report(
        y_test,
        predictions,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
    )

    all_reports.append(
        f"\n{model_name}\n{'-' * 40}\n{report}\n"
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Diabetes", "Diabetes"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_name} - Experiment C")

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        results_dir / f"day4_{safe_name}_confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# 5. SAVE EVALUATION RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_path = results_dir / "day4_evaluation_metrics.csv"
results_df.to_csv(results_path, index=False)

reports_path = results_dir / "day4_classification_reports.txt"

with open(reports_path, "w", encoding="utf-8") as file:
    file.write("\n".join(all_reports))


# --------------------------------------------------
# 6. COMPARE WITH ORIGINAL PAPER
# --------------------------------------------------

paper_results = pd.DataFrame([
    {
        "Model": "Gradient Boosting",
        "Paper Accuracy (%)": 81.25,
        "Paper Precision": 0.7600,
        "Paper Recall": 0.6290,
        "Paper F1-score": 0.6964
    },
    {
        "Model": "Logistic Regression",
        "Paper Accuracy (%)": 80.73,
        "Paper Precision": 0.7660,
        "Paper Recall": 0.5806,
        "Paper F1-score": 0.6605
    },
    {
        "Model": "SVM",
        "Paper Accuracy (%)": 80.21,
        "Paper Precision": 0.7400,
        "Paper Recall": 0.5968,
        "Paper F1-score": 0.6607
    },
    {
        "Model": "KNN",
        "Paper Accuracy (%)": 78.13,
        "Paper Precision": 0.7273,
        "Paper Recall": 0.5161,
        "Paper F1-score": 0.6038
    }
])

comparison = results_df.merge(paper_results, on="Model")

comparison["Accuracy Difference (percentage points)"] = (
    comparison["Accuracy (%)"] - comparison["Paper Accuracy (%)"]
).round(2)

comparison_path = results_dir / "day4_paper_comparison.csv"
comparison.to_csv(comparison_path, index=False)

print("\n\n========== FINAL EVALUATION ==========")
print(results_df.to_string(index=False))

print("\n========== PAPER COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nFiles saved in:", results_dir)
print("Day 4 evaluation completed!")
