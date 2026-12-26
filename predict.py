
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "traffic_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
# Use a single CPU worker for lightweight batch predictions.
model.n_jobs = 1
feature_columns = artifact["feature_columns"]
categorical_columns = artifact["categorical_columns"]


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

REQUIRED_COLUMNS = [
    "direction",
    "current_queue",
    "previous_queue",
    "current_arrivals",
    "average_recent_arrivals",
    "service_capacity",
    "traffic_period"
]


def validate_traffic_data(traffic_data):
    """Check that all required prediction features are present."""

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in traffic_data
    ]

    if missing:
        raise ValueError(
            f"Missing input features: {missing}"
        )


# ============================================================
# 3. BATCH PREDICTION
# ============================================================

def predict_next_queues(traffic_data_list):
    """
    Predict next queue lengths for multiple directions
    using one model prediction call.

    Input:
        List of traffic dictionaries.

    Output:
        List of predicted queue lengths.
    """

    if not traffic_data_list:
        return []

    # Validate every input dictionary.
    for traffic_data in traffic_data_list:
        validate_traffic_data(traffic_data)

    # Convert all inputs into one DataFrame.
    input_df = pd.DataFrame(traffic_data_list)

    # Encode categorical features.
    input_df = pd.get_dummies(
        input_df,
        columns=categorical_columns
    )

    # Match the exact training feature structure.
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict all directions in one call.
    predictions = model.predict(input_df)

    # Queue length cannot be negative.
    return [
        max(0, float(prediction))
        for prediction in predictions
    ]


# ============================================================
# 4. SINGLE PREDICTION
# ============================================================

def predict_next_queue(traffic_data):
    """
    Predict the next queue for one direction.

    Kept for backward compatibility with existing code.
    """

    predictions = predict_next_queues([traffic_data])

    return predictions[0]


# ============================================================
# 5. TEST PREDICTION
# ============================================================

if __name__ == "__main__":

    sample_traffic = {
        "direction": "North",
        "current_queue": 12,
        "previous_queue": 10,
        "current_arrivals": 5,
        "average_recent_arrivals": 4.2,
        "service_capacity": 3,
        "traffic_period": "Rush Hour"
    }

    predicted_queue = predict_next_queue(sample_traffic)

    print("\nSIGNALMIND TRAFFIC PREDICTION")
    print("------------------------------")
    print(f"Direction: {sample_traffic['direction']}")
    print(f"Current queue: {sample_traffic['current_queue']}")
    print(f"Predicted next queue: {predicted_queue:.2f}")
