
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_FOLDER / "traffic_dataset.csv"
MODEL_PATH = PROJECT_FOLDER / "traffic_model.joblib"


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run generate_dataset.py first."
    )

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print(f"Total records: {len(data)}")


# --------------------------------------------------
# 3. Select features and target
# --------------------------------------------------

FEATURE_COLUMNS = [
    "direction",
    "current_queue",
    "previous_queue",
    "current_arrivals",
    "average_recent_arrivals",
    "service_capacity",
    "traffic_period"
]

CATEGORICAL_COLUMNS = ["direction", "traffic_period"]

X = data[FEATURE_COLUMNS]
y = data["next_queue"]


# Convert categorical values into numerical columns.
X = pd.get_dummies(X, columns=CATEGORICAL_COLUMNS)

# Remember the exact training columns for future predictions.
feature_columns = list(X.columns)


# --------------------------------------------------
# 4. Split data without simulation leakage
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=data["simulation_id"])
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]


# --------------------------------------------------
# 5. Train Random Forest model
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 6. Evaluate model
# --------------------------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

baseline_predictions = X_test["current_queue"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\nMODEL PERFORMANCE")
print("------------------------------")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2 Score: {r2:.3f}")
print(f"Baseline MAE: {baseline_mae:.3f}")


# --------------------------------------------------
# 7. Save trained model
# --------------------------------------------------

model_artifact = {
    "model": model,
    "feature_columns": feature_columns,
    "categorical_columns": CATEGORICAL_COLUMNS
}

joblib.dump(model_artifact, MODEL_PATH)

print("\nModel saved successfully.")
print(f"Saved at: {MODEL_PATH}")


# --------------------------------------------------
# 8. Display feature importance
# --------------------------------------------------

importance = pd.Series(
    model.feature_importances_,
    index=feature_columns
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE")
print("------------------------------")
print(importance.head(10))
