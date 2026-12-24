
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# 1. Load saved model
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "traffic_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
categorical_columns = artifact["categorical_columns"]


# --------------------------------------------------
# 2. Prediction function
# --------------------------------------------------

def predict_next_queue(traffic_data):

    required_columns = [
        "direction",
        "current_queue",
        "previous_queue",
        "current_arrivals",
        "average_recent_arrivals",
        "service_capacity",
        "traffic_period"
    ]

    # Check that all required inputs are present.
    missing = [
        column for column in required_columns
        if column not in traffic_data
    ]

    if missing:
        raise ValueError(
            f"Missing input features: {missing}"
        )

    # Convert input dictionary into a DataFrame.
    input_df = pd.DataFrame([traffic_data])

    # Convert categorical values into numerical columns.
    input_df = pd.get_dummies(
        input_df,
        columns=categorical_columns
    )

    # Match the exact columns used during training.
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Generate prediction.
    prediction = model.predict(input_df)[0]

    # Queue length cannot be negative.
    return max(0, float(prediction))


# --------------------------------------------------
# 3. Test prediction
# --------------------------------------------------

if __name__ == "__main__":

    sample_traffic = {
        "direction": "North",
        "current_queue": 12,
        "previous_queue": 10,
        "current_arrivals": 5,
        "average_recent_arrivals": 4.2,
        "service_capacity": 3,
        "traffic_period": "rush_hour"
    }

    predicted_queue = predict_next_queue(sample_traffic)

    print("\nSIGNALMIND TRAFFIC PREDICTION")
    print("------------------------------")
    print(f"Direction: {sample_traffic['direction']}")
    print(f"Current queue: {sample_traffic['current_queue']}")
    print(f"Predicted next queue: {predicted_queue:.2f}")
