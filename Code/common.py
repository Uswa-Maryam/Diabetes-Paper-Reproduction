"""Shared settings, data loading, split and model definitions.

Every script imports from here so that all experiments use the SAME data
cleaning, the SAME train/test split and the SAME model definitions.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "Dataset" / "diabetes.csv"
RESULTS_DIR = BASE_DIR / "Results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42          # the one split used by every single-split experiment
TEST_SIZE = 0.25   # same as the paper (576 train / 192 test)

# Physiologically impossible zeros = missing measurements
ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Results reported in the paper (Table 1), in percent
PAPER_RESULTS = pd.DataFrame([
    {"Model": "Gradient Boosting", "Paper Accuracy": 81.25, "Paper Precision": 76.00, "Paper Recall": 62.90, "Paper F1": 69.64},
    {"Model": "Logistic Regression", "Paper Accuracy": 80.73, "Paper Precision": 76.60, "Paper Recall": 58.06, "Paper F1": 66.05},
    {"Model": "SVM", "Paper Accuracy": 80.21, "Paper Precision": 74.00, "Paper Recall": 59.68, "Paper F1": 66.07},
    {"Model": "KNN", "Paper Accuracy": 78.13, "Paper Precision": 72.73, "Paper Recall": 51.61, "Paper F1": 60.38},
])


def load_data(clean=True):
    """Return X, y. With clean=True the impossible zeros become NaN."""
    df = pd.read_csv(DATASET_PATH)
    X = df.drop("Outcome", axis=1).copy()
    y = df["Outcome"].copy()
    if clean:
        for column in ZERO_COLUMNS:
            X[column] = X[column].replace(0, np.nan)
    return X, y


def split(X, y, seed=SEED, stratify=True):
    """The shared 75/25 split (stratified so both sets keep the 65/35 class ratio)."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=seed,
                            stratify=y if stratify else None)


def raw_models(seed=SEED):
    """Default models exactly as a paper-style baseline would use them."""
    return {
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
    }


def pipelines(seed=SEED):
    """Default models with median imputation (+ scaling where it matters)."""
    imp = lambda: ("imputer", SimpleImputer(strategy="median"))
    sc = lambda: ("scaler", StandardScaler())
    return {
        "Gradient Boosting": Pipeline([imp(), ("model", GradientBoostingClassifier(random_state=seed))]),
        "Logistic Regression": Pipeline([imp(), sc(), ("model", LogisticRegression(max_iter=2000))]),
        "SVM": Pipeline([imp(), sc(), ("model", SVC())]),
        "KNN": Pipeline([imp(), sc(), ("model", KNeighborsClassifier())]),
    }


def search_spaces(seed=SEED):
    """Hyperparameter grids (Experiment C). Used by Experiment C and nested CV."""
    p = pipelines(seed)
    return {
        "Gradient Boosting": (p["Gradient Boosting"], {
            "model__n_estimators": [50, 100, 150, 200],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [1, 2, 3],
            "model__min_samples_split": [2, 5],
        }),
        "Logistic Regression": (p["Logistic Regression"], {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["liblinear", "lbfgs"],
        }),
        "SVM": (p["SVM"], {
            "model__C": [0.1, 1, 10, 100],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", "auto"],
        }),
        "KNN": (p["KNN"], {
            "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        }),
    }


def tuned_models(seed=SEED):
    """Pipelines configured with the best parameters found by Experiment C.

    Reads Results/experiment_c_best_parameters.csv, so nothing is hard-coded.
    Run experiment_c.py first.
    """
    path = RESULTS_DIR / "experiment_c_best_parameters.csv"
    if not path.exists():
        raise FileNotFoundError("Run experiment_c.py first: " + str(path))
    best = pd.read_csv(path)
    models = pipelines(seed)
    for _, row in best.iterrows():
        models[row["Model"]].set_params(**ast.literal_eval(row["Best Parameters"]))
    return models
