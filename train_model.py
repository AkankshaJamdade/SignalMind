
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_FOLDER / "traffic_dataset.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# ------------------------------------------------
# 2. SELECT FEATURES AND TARGET
# ------------------------------------------------

features = [
    "direction",
    "current_queue",
    "previous_queue",
    "current_arrivals",
    "average_recent_arrivals",
    "service_capacity",
    "traffic_period"
]

target = "next_queue"

X = df[features]
y = df[target]

# Convert categorical features into numerical columns
X = pd.get_dummies(
    X,
    columns=["direction", "traffic_period"],
    dtype=int
)


# ------------------------------------------------
# 3. SPLIT DATA WITHOUT SIMULATION LEAKAGE
# ------------------------------------------------

# Keep entire simulations separate between training and testing
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        X,
        y,
        groups=df["simulation_id"]
    )
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]


# ------------------------------------------------
# 4. CREATE RANDOM FOREST MODEL
# ------------------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)


# ------------------------------------------------
# 5. TRAIN THE MODEL
# ------------------------------------------------

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ------------------------------------------------
# 6. MAKE PREDICTIONS
# ------------------------------------------------

predictions = model.predict(X_test)


# ------------------------------------------------
# 7. EVALUATE MODEL
# ------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

# Simple baseline: predict next queue = current queue
baseline_predictions = df.iloc[test_indices]["current_queue"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)


# ------------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------------

print("\n" + "=" * 55)
print("SIGNALMIND - ML MODEL EVALUATION")
print("=" * 55)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nModel Performance:")

print("Mean Absolute Error (MAE):", round(mae, 3))
print("Root Mean Squared Error (RMSE):", round(rmse, 3))
print("R2 Score:", round(r2, 3))

print("\nBaseline Comparison:")

print("Baseline MAE:", round(baseline_mae, 3))
print("Random Forest MAE:", round(mae, 3))


# ------------------------------------------------
# 9. SHOW SAMPLE PREDICTIONS
# ------------------------------------------------

comparison = pd.DataFrame({
    "Actual Queue": y_test.iloc[:10].values,
    "Predicted Queue": np.round(predictions[:10], 2)
})

print("\nSample Predictions:")
print(comparison.to_string(index=False))


# ------------------------------------------------
# 10. FEATURE IMPORTANCE
# ------------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nMost Important Features:")
print(importance.head(10).to_string(index=False))


print("\nSignalMind ML training completed!")
