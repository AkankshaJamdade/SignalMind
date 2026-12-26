
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_FOLDER / "traffic_dataset.csv"
MODEL_PATH = PROJECT_FOLDER / "traffic_model.joblib"

CATEGORICAL_COLUMNS = ["direction", "traffic_period"]

FEATURE_COLUMNS_RAW = [
    "direction",
    "current_queue",
    "previous_queue",
    "current_arrivals",
    "average_recent_arrivals",
    "service_capacity",
    "traffic_period"
]

TARGET_COLUMN = "next_queue"


# --------------------------------------------------
# 2. LOAD DATA AND TRAINED MODEL
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run generate_dataset.py first."
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

dataset = pd.read_csv(DATASET_PATH)
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
categorical_columns = artifact["categorical_columns"]

print("\nSIGNALMIND - ML PREDICTION VALIDATION")
print("=" * 55)

print(f"Dataset rows: {len(dataset)}")
print("Model loaded successfully.")


# --------------------------------------------------
# 3. VALIDATE DATASET STRUCTURE
# --------------------------------------------------

required_columns = (
    FEATURE_COLUMNS_RAW
    + [TARGET_COLUMN, "simulation_id"]
)

missing_columns = [
    column
    for column in required_columns
    if column not in dataset.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

X = dataset[FEATURE_COLUMNS_RAW]
y = dataset[TARGET_COLUMN]
groups = dataset["simulation_id"]


# --------------------------------------------------
# 4. RECREATE UNSEEN TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

_, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_test = X.iloc[test_indices].copy()
y_test = y.iloc[test_indices].copy()

# Convert categorical features into model columns.
X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)

# Match the exact feature structure used during training.
X_test = X_test.reindex(
    columns=feature_columns,
    fill_value=0
)

print(f"Test rows: {len(X_test)}")
print(
    "Unseen test simulations:",
    groups.iloc[test_indices].nunique()
)


# --------------------------------------------------
# 5. GENERATE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)

# Queue lengths cannot be negative.
predictions = np.maximum(0, predictions)


# --------------------------------------------------
# 6. CALCULATE OVERALL METRICS
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

# Simple baseline: predict using the current queue.
baseline_predictions = dataset.iloc[
    test_indices
]["current_queue"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

improvement = (
    (baseline_mae - mae) / baseline_mae * 100
    if baseline_mae != 0
    else 0
)

print("\nOVERALL MODEL PERFORMANCE")
print("-" * 55)

print(f"MAE:                 {mae:.3f}")
print(f"RMSE:                {rmse:.3f}")
print(f"R2 Score:            {r2:.3f}")
print(f"Baseline MAE:        {baseline_mae:.3f}")
print(f"MAE improvement:     {improvement:.2f}%")


# --------------------------------------------------
# 7. PERFORMANCE BY TRAFFIC PERIOD
# --------------------------------------------------

test_periods = dataset.iloc[
    test_indices
]["traffic_period"].reset_index(drop=True)

actual_values = y_test.reset_index(drop=True)

prediction_values = pd.Series(predictions)

print("\nPERFORMANCE BY TRAFFIC PERIOD")
print("-" * 55)

for period in sorted(test_periods.unique()):

    mask = test_periods == period

    period_actual = actual_values[mask]
    period_predictions = prediction_values[mask]

    period_mae = mean_absolute_error(
        period_actual,
        period_predictions
    )

    period_rmse = np.sqrt(
        mean_squared_error(
            period_actual,
            period_predictions
        )
    )

    print(f"\n{period}")
    print(f"  Samples: {mask.sum()}")
    print(f"  MAE:     {period_mae:.3f}")
    print(f"  RMSE:    {period_rmse:.3f}")


# --------------------------------------------------
# 8. SAVE DETAILED PREDICTIONS
# --------------------------------------------------

results = dataset.iloc[test_indices][
    [
        "simulation_id",
        "direction",
        "step",
        "traffic_period",
        "current_queue",
        "next_queue"
    ]
].copy()

results["predicted_queue"] = predictions
results["absolute_error"] = np.abs(
    results["next_queue"] - results["predicted_queue"]
)

OUTPUT_PATH = (
    PROJECT_FOLDER / "model_validation_results.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 55)
print("VALIDATION COMPLETED SUCCESSFULLY")
print(f"Detailed results saved to: {OUTPUT_PATH.name}")
print("=" * 55)
