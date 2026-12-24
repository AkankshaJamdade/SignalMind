# SignalMind 🚦

### AI-Based Adaptive Traffic Management and Optimization System

SignalMind is an ongoing engineering project exploring intelligent traffic management using traffic simulation, machine learning, and adaptive signal control.

## Objectives

- Simulate vehicle arrivals and traffic queues.
- Monitor traffic conditions across four directions.
- Compare fixed-time and adaptive signal controllers.
- Generate synthetic traffic datasets.
- Predict future queue lengths using Machine Learning.
- Develop an ML-powered adaptive traffic controller.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Git and GitHub

## Current Development Progress

| Component | Status |
|---|---|
| Traffic simulation | Completed |
| Fixed-time controller | Completed |
| Adaptive controller | Completed |
| Controller comparison | Completed |
| Synthetic dataset generation | Completed |
| Random Forest training | Completed |
| Saved model and prediction integration | In progress |
| Dashboard | Planned |

## Machine Learning Results

Initial Random Forest evaluation on held-out synthetic simulations:

| Metric | Result |
|---|---:|
| MAE | 1.059 |
| RMSE | 1.326 |
| R² | 0.988 |

These results are preliminary and apply to the generated synthetic dataset. They do not represent validated real-world traffic prediction accuracy.

## Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd SignalMind
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Generate the dataset

```bash
python generate_dataset.py
```

### 4. Train the model

```bash
python train_model.py
```

## Project Structure

The project is currently being organized into separate modules for simulation, data generation, machine learning, and traffic control.

## Development Approach

SignalMind is developed incrementally. Each milestone includes implementation, testing, evaluation, and documentation.

## License

To be added.

## ML Model Training and Prediction

SignalMind uses a Random Forest Regressor to predict the next traffic queue length.

### Model Training

Run:

```bash
python train_model.py
```

The script:
- Loads the generated traffic dataset.
- Preprocesses categorical features.
- Splits data by simulation ID to reduce data leakage.
- Trains a Random Forest model.
- Evaluates model performance.
- Saves the trained model as `traffic_model.joblib`.

### Traffic Prediction

Run:

```bash
python predict.py
```

The prediction module:
- Loads the saved model.
- Accepts traffic conditions as input.
- Applies the same feature preprocessing used during training.
- Predicts the next queue length.

### Preliminary Model Results

| Metric | Result |
|---|---:|
| MAE | 1.059 |
| RMSE | 1.326 |
| R² | 0.988 |
| Baseline MAE | 2.292 |

**Note:** These results are from a synthetic traffic dataset. They do not represent validated real-world traffic prediction performance.
