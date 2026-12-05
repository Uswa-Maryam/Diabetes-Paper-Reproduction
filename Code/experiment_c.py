
# ==========================================
# EXPERIMENT C: HYPERPARAMETER TUNING
# Diabetes Prediction - Four ML Algorithms
# ==========================================

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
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


# 4. Treat impossible zero measurements as missing
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)


# 5. Split dataset (same split as the baseline and B)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 6. Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Define models and parameter combinations
searches = {

    "Gradient Boosting": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingClassifier(random_state=42))
        ]),
        {
            "model__n_estimators": [50, 100, 150, 200],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [1, 2, 3],
            "model__min_samples_split": [2, 5],
        }
    ),

    "Logistic Regression": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["liblinear", "lbfgs"]
        }
    ),

    "SVM": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC())
        ]),
        {
            "model__C": [0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto"]
        }
    ),

    "KNN": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())
        ]),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        }
    )
}


# 8. Tune, train and evaluate each model
results = []
best_parameters = []
predictions = pd.DataFrame({
    "Actual Outcome": y_test.reset_index(drop=True)
})

for model_name, (pipeline, parameter_grid) in searches.items():

    print("\n===================================")
    print("Tuning:", model_name)
    print("===================================")

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    # Search using training data only
    grid_search.fit(X_train, y_train)

    # Best model selected by cross-validation
    best_model = grid_search.best_estimator_

    # Evaluate once on the untouched test set
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Best CV accuracy:",
          round(grid_search.best_score_ * 100, 2), "%")

    print("Test accuracy:",
          round(accuracy * 100, 2), "%")

    print("Best parameters:")
    print(grid_search.best_params_)

    results.append({
        "Model": model_name,
        "Best CV Accuracy": round(grid_search.best_score_ * 100, 2),
        "Test Accuracy": round(accuracy * 100, 2),
        **extra_metrics(y_test, y_pred)
    })

    best_parameters.append({
        "Model": model_name,
        "Best Parameters": str(grid_search.best_params_)
    })

    predictions[model_name] = y_pred


# 9. Display results
results_df = pd.DataFrame(results)
parameters_df = pd.DataFrame(best_parameters)

print("\n========== EXPERIMENT C RESULTS ==========")
print(results_df.to_string(index=False))


# 10. Save results separately
results_df.to_csv(
    RESULTS_DIR / "experiment_c_accuracy.csv",
    index=False
)

parameters_df.to_csv(
    RESULTS_DIR / "experiment_c_best_parameters.csv",
    index=False
)

predictions.to_csv(
    RESULTS_DIR / "experiment_c_predictions.csv",
    index=False
)

print("\nExperiment C completed successfully.")
print("Results saved in the results folder.")
