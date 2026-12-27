
from traffic_simulator import (
    average,
    generate_arrival_schedule,
    run_simulation,
)
from predict import predict_next_queue

def test_average():
    assert average([10, 20, 30]) == 20


def test_arrival_schedule_is_reproducible():
    schedule1 = generate_arrival_schedule("normal", 42)
    schedule2 = generate_arrival_schedule("normal", 42)

    assert schedule1 == schedule2


def test_different_seeds_generate_different_schedules():
    schedule1 = generate_arrival_schedule("normal", 42)
    schedule2 = generate_arrival_schedule("normal", 43)

    assert schedule1 != schedule2


def test_simulation_returns_required_metrics():
    schedule = generate_arrival_schedule("normal", 42)
    result = run_simulation("adaptive", schedule)

    required_metrics = [
        "total_arrivals",
        "total_passed",
        "remaining",
        "throughput",
        "average_queue",
        "maximum_queue",
        "total_waiting_time",
        "average_waiting_time",
        "maximum_wait",
    ]

    for metric in required_metrics:
        assert metric in result


def test_simulation_throughput_is_valid():
    schedule = generate_arrival_schedule("normal", 42)
    result = run_simulation("adaptive", schedule)

    assert 0 <= result["throughput"] <= 100


def test_simulation_vehicle_count_is_consistent():
    schedule = generate_arrival_schedule("normal", 42)
    result = run_simulation("adaptive", schedule)

    assert (
        result["total_passed"] + result["remaining"]
        == result["total_arrivals"]
    )
def test_all_controllers_run_successfully():
    schedule = generate_arrival_schedule("normal", 42)

    for controller in ["fixed", "adaptive", "ml"]:
        result = run_simulation(controller, schedule)

        assert result["total_arrivals"] > 0
        assert result["total_passed"] >= 0
        assert result["remaining"] >= 0



def test_ml_prediction_returns_valid_value():
    traffic_data = {
        "direction": "North",
        "current_queue": 10,
        "previous_queue": 8,
        "current_arrivals": 3,
        "average_recent_arrivals": 2.5,
        "service_capacity": 3,
        "traffic_period": "Normal",
    }

    prediction = predict_next_queue(traffic_data)

    assert isinstance(prediction, float)
    assert prediction >= 0