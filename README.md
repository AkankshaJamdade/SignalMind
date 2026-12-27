[![SignalMind CI](https://github.com/AkankshaJamdade/SignalMind/actions/workflows/tests.yml/badge.svg)](https://github.com/AkankshaJamdade/SignalMind/actions/workflows/tests.yml)

# 🚦 SignalMind
### AI-Based Adaptive Traffic Management and Optimization System

SignalMind is an engineering project that explores intelligent traffic management through traffic simulation, adaptive signal control, and machine learning.


It simulates traffic conditions across a four-way intersection, compares different signal-control strategies, predicts upcoming queue lengths, and provides an interactive dashboard for analyzing performance.
## 📸 Dashboard Preview

### Main Dashboard
![SignalMind Overview](screenshots/01-signalmind-overview.png)

### Controller Performance Comparison
![Controller Comparison](screenshots/02-controller-comparison.webp)

### Traffic Queue Analysis
![Queue Analysis](screenshots/03-queue-analysis.webp)

### Waiting Time Analysis
![Waiting Time](screenshots/04-waiting-time-analysis.webp)

### Traffic Flow Analysis
![Throughput Analysis](screenshots/05-throughput-analysis.webp)

### Machine Learning Validation
![ML Validation](screenshots/06-ml-validation.png)

> **Project status:** Core simulation, ML pipeline, controller benchmarking, and Streamlit dashboard implemented. Further improvements and real-world validation remain future work.
Automated Tests: 8 passing
---

## 1. Project Objectives

- Simulate vehicle arrivals and queue formation across four directions.
- Monitor traffic density, queue lengths, and waiting times.
- Compare fixed-time and adaptive traffic signal strategies.
- Generate reproducible synthetic traffic datasets.
- Predict upcoming queue lengths using Machine Learning.
- Evaluate whether ML-based predictions can improve traffic signal decisions.
- Visualize simulation results through an interactive dashboard.

## 2. Key Features

### Traffic Simulation
- Four-way intersection simulation.
- Multiple traffic scenarios: Normal, Heavy, Uneven, and Bursty.
- Reproducible experiments using random seeds.
- Vehicle arrival and queue tracking.

### Traffic Signal Controllers

| Controller | Description |
|---|---|
| Fixed-Time | Provides a fixed service capacity to each direction. |
| Adaptive | Allocates service based on queue conditions and waiting time. |
| ML Adaptive | Uses predicted queue lengths along with waiting-time and queue information to prioritize traffic. |

All controllers are evaluated using the same arrival schedules for fair comparison.

### Machine Learning
- Synthetic dataset generation.
- Random Forest Regression.
- Simulation-level train/test splitting.
- Batch queue prediction.
- Model evaluation using MAE, RMSE, and R².

### Interactive Dashboard
- Scenario selection.
- Configurable simulation seeds.
- Controller performance comparison.
- Queue, waiting-time, and throughput charts.
- ML prediction evaluation.

 ### Automated Testing
- Pytest-based automated test suite.
- Tests for traffic simulation and reproducibility.
- Validation of all three traffic controllers.
- ML prediction output validation.
- Vehicle accounting and throughput checks.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Random Forest | Queue prediction |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |
| Git & GitHub | Version control |

## 4. System Architecture

```text
Traffic Arrival Generation
          |
          v
   Traffic Simulation
          |
          v
   Signal Controllers
    /      |       \
 Fixed  Adaptive   ML Adaptive
    \      |       /
          |
          v
 Performance Evaluation
          |
          v
   Streamlit Dashboard


Synthetic Dataset
        |
        v
  Data Preprocessing
        |
        v
 Random Forest Training
        |
        v
  Saved ML Model
        |
        v
  Queue Prediction
        |
        v
   ML Adaptive Controller
```

## 5. Machine Learning Results

The Random Forest model was evaluated on held-out synthetic simulations.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.059 |
| Root Mean Squared Error (RMSE) | 1.326 |
| R² Score | 0.988 |
| Baseline MAE | 2.292 |

The model achieved approximately **53.8% lower MAE than the baseline** on this offline evaluation.

**Important:** These metrics measure performance on generated synthetic traffic data. They do not establish real-world traffic prediction accuracy.

## 6. Controller Benchmarking

The three controllers were tested across four scenarios using five random seeds per scenario.

Selected results:

| Scenario | Controller | Average Queue | Throughput |
|---|---|---:|---:|
| Normal | Fixed-Time | 11.96 | 100% |
| Normal | Adaptive | 11.57 | 100% |
| Normal | ML Adaptive | 11.57 | 100% |
| Uneven | Fixed-Time | 82.98 | 52.31% |
| Uneven | Adaptive | 0.73 | 99.84% |
| Uneven | ML Adaptive | 0.73 | 99.84% |

*Values are averages across five seeds. Average queue is measured in simulated vehicles; throughput is a percentage.*

### Initial Observations

- Adaptive control performs particularly well under uneven traffic demand.
- Under normal traffic, adaptive controllers achieve slightly lower average queues than fixed-time control.
- The ML controller makes different decisions from the adaptive controller, but has not yet demonstrated consistent overall performance improvement.
- Heavy traffic can exceed the available service capacity, resulting in persistent queues.

These findings are specific to the current simulation design and assumptions.

## 7. Project Structure

```text
SignalMind/
├── app.py
├── traffic_simulator.py
├── generate_dataset.py
├── train_model.py
├── predict.py
├── validate_model.py
├── model_validation_results.csv
├── requirements.txt
├── README.md
├── .gitignore
├── screenshots/
│   ├── 01-signalmind-overview.png
│   ├── 02-controller-comparison.webp
│   ├── 03-queue-analysis.webp
│   ├── 04-waiting-time-analysis.webp
│   ├── 05-throughput-analysis.webp
│   └── 06-ml-validation.png
└── tests/
    └── test_traffic_simulator.py
```


## 8. Installation and Setup

### Prerequisites
- Python 3.10 or later
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/AkankshaJamdade/SignalMind.git
cd SignalMind
```

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Generate the synthetic dataset

```bash
python generate_dataset.py
```

### Step 4: Train the ML model

```bash
python train_model.py
```

### Step 5: Validate the model

```bash
python validate_model.py
```

### Step 6: Run the traffic simulation benchmark

```bash
python traffic_simulator.py
```

### Step 7: Launch the dashboard

```bash
streamlit run app.py
```
### Step 8: Run automated tests

```bash
python -m pytest -v
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

## 9. Experimental Methodology

To make controller comparisons more meaningful:

- All controllers receive identical traffic arrival schedules for each seed.
- Multiple random seeds are used to reduce dependence on a single simulation run.
- Four different traffic scenarios test different demand patterns.
- Performance is measured using queue lengths, waiting times, throughput, and remaining vehicles.
- Model prediction performance is evaluated separately from controller performance.

## 10. Limitations and Future Work

Current limitations:
- Traffic data is synthetically generated.
- The simulation does not use real traffic camera feeds or live road sensors.
- Simulation steps do not represent actual seconds.
- The current ML model has not been validated using real-world traffic datasets.
- ML-based control has not yet shown consistent improvement over the adaptive baseline.

Planned improvements:
- Integrate real-world traffic datasets.
- Explore computer vision for vehicle detection and counting.
- Improve ML prediction under high-demand conditions.
- Investigate stronger optimization and reinforcement learning approaches.
- Extend the simulation to multiple connected intersections.
- Improve experimental evaluation and model generalization.

## 11. Development Approach

SignalMind is developed incrementally, with an emphasis on modular code, reproducible experiments, performance evaluation, and transparent documentation.

The project aims to explore how data-driven prediction and adaptive algorithms can contribute to more efficient traffic management.

## 12. License

No open-source license has been added yet. All rights and permissions remain with the repository owner unless a license is specified.
