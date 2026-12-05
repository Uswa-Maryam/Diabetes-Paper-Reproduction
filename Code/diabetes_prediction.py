# ==========================================
# Diabetes Prediction 
# Training Four Machine Learning Algorithms
# ==========================================

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from metrics import extra_metrics


# 1. Set project folders
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "Dataset" / "diabetes.csv"
RESULTS_DIR = BASE_DIR / "Results"

RESULTS_DIR.mkdir(exist_ok=True)


# 2. Load the original dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
# Check zero values
columns_to_check = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nZero values in each column:")
print(df[columns_to_check].eq(0).sum())

# 3. Separate input features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)


# 4. Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)
print("\nTraining data distribution:")
print(y_train.value_counts())

print("\nTesting data distribution:")
print(y_test.value_counts())

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nFeatures used:")
print(list(X.columns))

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining data distribution:")
print(y_train.value_counts())

print("\nTesting data distribution:")
print(y_test.value_counts())

print("\nFeatures used:")
print(list(X.columns))


# 5. Create the four machine learning models
models = {
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}


# 6. Train and test each model
results = []
predictions = pd.DataFrame({
    "Actual Outcome": y_test.reset_index(drop=True)
})

for model_name, model in models.items():

    print("\n------------------------------")
    print("Model:", model_name)

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Save model accuracy
    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy * 100, 2),
        **extra_metrics(y_test, y_pred)
    })

    # Save predictions
    predictions[model_name] = y_pred


# 7. Create a results table
results_df = pd.DataFrame(results)

print("\n========== MODEL ACCURACY RESULTS ==========")
print(results_df.to_string(index=False))


# 8. Save accuracy results
results_df.to_csv(
    RESULTS_DIR / "day3_model_accuracy.csv",
    index=False
)


# 9. Save model predictions
predictions.to_csv(
    RESULTS_DIR / "day3_predictions.csv",
    index=False
)


print("\n===================================")
print("Accuracy results saved in results folder.")
print("Predictions saved in results folder.")
print("===================================")