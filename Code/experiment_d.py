
# ==========================================
# EXPERIMENT D: FEATURE SELECTION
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
from sklearn.feature_selection import SelectKBest, f_classif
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


# 4. Replace zero values with missing values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)


# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 6. Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Define models and feature selection settings
searches = {

    "Gradient Boosting": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif)),
            ("model", GradientBoostingClassifier(random_state=42))
        ]),
        {
            "selector__k": [4, 5, 6, 7, 8],
            "model__n_estimators": [50, 100, 150],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [1, 2, 3]
        }
    ),

    "Logistic Regression": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        {
            "selector__k": [4, 5, 6, 7, 8],
            "model__C": [0.1, 1, 10, 100]
        }
    ),

    "SVM": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif)),
            ("scaler", StandardScaler()),
            ("model", SVC())
        ]),
        {
            "selector__k": [4, 5, 6, 7, 8],
            "model__C": [0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"]
        }
    ),

    "KNN": (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif)),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())
        ]),
        {
            "selector__k": [4, 5, 6, 7, 8],
            "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15],
            "model__weights": ["uniform", "distance"]
        }
    )
}


# 8. Tune each model
results = []
best_parameters = []
selected_features = []
predictions = pd.DataFrame({
    "Actual Outcome": y_test.reset_index(drop=True)
})

for model_name, (pipeline, parameter_grid) in searches.items():

    print("\n===================================")
    print("Feature selection and tuning:", model_name)
    print("===================================")

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    # Train using training data only
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Evaluate on untouched test data
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Best CV accuracy:",
          round(grid_search.best_score_ * 100, 2), "%")

    print("Test accuracy:",
          round(accuracy * 100, 2), "%")

    print("Best parameters:")
    print(grid_search.best_params_)

    # Find selected feature names
    selector = best_model.named_steps["selector"]

    selected = list(
        X.columns[selector.get_support()]
    )

    print("Selected features:")
    print(selected)

    results.append({
        "Model": model_name,
        "Best CV Accuracy": round(grid_search.best_score_ * 100, 2),
        "Test Accuracy": round(accuracy * 100, 2),
        **extra_metrics(y_test, y_pred),
        "Number of Features": len(selected)
    })

    best_parameters.append({
        "Model": model_name,
        "Best Parameters": str(grid_search.best_params_)
    })

    selected_features.append({
        "Model": model_name,
        "Selected Features": ", ".join(selected)
    })

    predictions[model_name] = y_pred


# 9. Display final results
results_df = pd.DataFrame(results)
parameters_df = pd.DataFrame(best_parameters)
features_df = pd.DataFrame(selected_features)

print("\n========== EXPERIMENT D RESULTS ==========")
print(results_df.to_string(index=False))


# 10. Save all results separately
results_df.to_csv(
    RESULTS_DIR / "experiment_d_accuracy.csv",
    index=False
)

parameters_df.to_csv(
    RESULTS_DIR / "experiment_d_best_parameters.csv",
    index=False
)

features_df.to_csv(
    RESULTS_DIR / "experiment_d_selected_features.csv",
    index=False
)

predictions.to_csv(
    RESULTS_DIR / "experiment_d_predictions.csv",
    index=False
)


print("\nExperiment D completed successfully.")
print("All Experiment D files saved in results folder.")
