
import random
from collections import deque

from predict import predict_next_queues


# ============================================================
# 1. CONFIGURATION
# ============================================================

SIMULATION_STEPS = 120
NUM_SEEDS = 5

DIRECTIONS = ["North", "South", "East", "West"]

FIXED_CAPACITY = 3
TOTAL_SERVICE_BUDGET = 12
REFERENCE_SERVICE_CAPACITY = 3

CONTROLLERS = ["fixed", "adaptive", "ml"]


# ============================================================
# 2. TRAFFIC SCENARIOS
# ============================================================

def get_traffic_period(step):
    """Return traffic-period label used during model training."""

    position = step % SIMULATION_STEPS

    if 30 <= position < 60:
        return "Rush Hour"

    if 90 <= position < 120:
        return "Low Traffic"

    return "Normal"


def generate_arrivals(scenario, step, direction, rng):
    """Generate vehicle arrivals for the selected scenario."""

    if scenario == "normal":

        period = get_traffic_period(step)

        if period == "Rush Hour":
            return rng.randint(2, 7)

        elif period == "Low Traffic":
            return rng.randint(0, 1)

        return rng.randint(0, 3)

    elif scenario == "heavy":

        return rng.randint(4, 8)

    elif scenario == "uneven":

        if direction == "North":
            return rng.randint(7, 10)

        return rng.randint(0, 2)

    elif scenario == "bursty":

        position = step % 30

        if 10 <= position < 20:
            return rng.randint(6, 10)

        return rng.randint(0, 2)

    raise ValueError(f"Unknown scenario: {scenario}")


def generate_arrival_schedule(scenario, seed):
    """
    Generate a reusable arrival schedule.

    Every controller receives exactly the same arrivals.
    """

    rng = random.Random(seed)

    schedule = []

    for step in range(SIMULATION_STEPS):

        arrivals = {}

        for direction in DIRECTIONS:

            arrivals[direction] = generate_arrivals(
                scenario,
                step,
                direction,
                rng
            )

        schedule.append(arrivals)

    return schedule


# ============================================================
# 3. CONTROLLER HELPER FUNCTIONS
# ============================================================

def serve_vehicle(queue, step):
    """Remove one vehicle and calculate its waiting time."""

    arrival_step = queue.popleft()

    return step - arrival_step


def get_oldest_wait(queue, step):
    """Calculate waiting time of the oldest vehicle."""

    if not queue:
        return 0

    return step - queue[0]


def choose_adaptive_direction(queues, step, rotation):
    """
    Adaptive V2 controller.

    Priority:
    1. Oldest waiting vehicle.
    2. Queue length.
    3. Rotating tie-break.
    """

    candidates = []

    for index, direction in enumerate(DIRECTIONS):

        queue = queues[direction]

        if not queue:
            continue

        oldest_wait = get_oldest_wait(queue, step)

        queue_length = len(queue)

        tie_break = -(
            (index - rotation) % len(DIRECTIONS)
        )

        priority = (
            oldest_wait,
            queue_length,
            tie_break
        )

        candidates.append(
            (priority, direction, index)
        )

    if not candidates:
        return None, rotation

    _, selected_direction, selected_index = max(candidates)

    new_rotation = (
        selected_index + 1
    ) % len(DIRECTIONS)

    return selected_direction, new_rotation


def choose_ml_direction(queues, predictions, step, rotation):
    """
    ML Adaptive controller.

    Priority:
    1. Predicted queue + weighted waiting time.
    2. Oldest waiting vehicle.
    3. Current queue length.
    4. Rotating tie-break.
    """

    candidates = []

    for index, direction in enumerate(DIRECTIONS):

        queue = queues[direction]

        if not queue:
            continue

        oldest_wait = get_oldest_wait(queue, step)

        queue_length = len(queue)

        predicted_queue = predictions[direction]

        tie_break = -(
            (index - rotation) % len(DIRECTIONS)
        )

        priority = (
            predicted_queue + 0.5 * oldest_wait,
            oldest_wait,
            queue_length,
            tie_break
        )

        candidates.append(
            (priority, direction, index)
        )

    if not candidates:
        return None, rotation

    _, selected_direction, selected_index = max(candidates)

    new_rotation = (
        selected_index + 1
    ) % len(DIRECTIONS)

    return selected_direction, new_rotation


# ============================================================
# 4. ML PREDICTION
# ============================================================


def get_ml_predictions(
    pre_arrival_queues,
    previous_queues,
    current_arrivals,
    arrival_history,
    step
):
    """Predict next queues for all directions in one batch."""

    traffic_data_list = []

    for direction in DIRECTIONS:

        recent_arrivals = arrival_history[direction][-3:]

        average_recent_arrivals = (
            sum(recent_arrivals) / len(recent_arrivals)
        )

        traffic_data = {
            "direction": direction,
            "current_queue": pre_arrival_queues[direction],
            "previous_queue": previous_queues[direction],
            "current_arrivals": current_arrivals[direction],
            "average_recent_arrivals": average_recent_arrivals,
            "service_capacity": REFERENCE_SERVICE_CAPACITY,
            "traffic_period": get_traffic_period(step)
        }

        traffic_data_list.append(traffic_data)

    # One batch prediction call for all four directions.
    prediction_values = predict_next_queues(
        traffic_data_list
    )

    return {
        direction: prediction
        for direction, prediction in zip(
            DIRECTIONS,
            prediction_values
        )
    }


# ============================================================
# 5. SIMULATION ENGINE
# ============================================================

def run_simulation(controller_name, arrival_schedule):
    """Run one controller against a fixed arrival schedule."""

    queues = {
        direction: deque()
        for direction in DIRECTIONS
    }

    previous_queues = {
        direction: 0
        for direction in DIRECTIONS
    }

    arrival_history = {
        direction: []
        for direction in DIRECTIONS
    }

    total_arrivals = 0
    total_passed = 0

    total_waiting_time = 0
    maximum_wait = 0

    cumulative_queue = 0
    queue_observations = 0
    maximum_queue = 0

    rotation = 0
    adaptive_rotation = 0

    # V5: ML validation tracking
    prediction_absolute_errors = []
    prediction_squared_errors = []

    ml_decisions_compared = 0
    ml_decisions_different = 0

    # Run each simulation step
    for step in range(SIMULATION_STEPS):

        # Queue lengths before current arrivals
        pre_arrival_queues = {
            direction: len(queues[direction])
            for direction in DIRECTIONS
        }

        current_arrivals = arrival_schedule[step]
        step_predictions = None

        # Add new vehicles
        for direction in DIRECTIONS:

            arrivals = current_arrivals[direction]
            total_arrivals += arrivals

            arrival_history[direction].append(arrivals)

            for _ in range(arrivals):
                queues[direction].append(step)

        # Track maximum queue
        for direction in DIRECTIONS:
            maximum_queue = max(
                maximum_queue,
                len(queues[direction])
            )

        # ================================================
        # CONTROLLER 1: FIXED-TIME
        # ================================================

        if controller_name == "fixed":

            for direction in DIRECTIONS:

                passed_this_direction = 0

                while (
                    queues[direction]
                    and passed_this_direction < FIXED_CAPACITY
                ):

                    waiting_time = serve_vehicle(
                        queues[direction],
                        step
                    )

                    total_waiting_time += waiting_time

                    maximum_wait = max(
                        maximum_wait,
                        waiting_time
                    )

                    total_passed += 1
                    passed_this_direction += 1

        # ================================================
        # CONTROLLER 2: ADAPTIVE V2
        # ================================================

        elif controller_name == "adaptive":

            for _ in range(TOTAL_SERVICE_BUDGET):

                direction, rotation = choose_adaptive_direction(
                    queues,
                    step,
                    rotation
                )

                if direction is None:
                    break

                waiting_time = serve_vehicle(
                    queues[direction],
                    step
                )

                total_waiting_time += waiting_time

                maximum_wait = max(
                    maximum_wait,
                    waiting_time
                )

                total_passed += 1

        # ================================================
        # CONTROLLER 3: ML ADAPTIVE
        # ================================================

        elif controller_name == "ml":

            predictions = get_ml_predictions(
                pre_arrival_queues,
                previous_queues,
                current_arrivals,
                arrival_history,
                step
            )

            step_predictions = predictions

            for _ in range(TOTAL_SERVICE_BUDGET):

                # Find what Adaptive V2 would select
                # on the same current queue state.
                adaptive_direction, adaptive_rotation = (
                    choose_adaptive_direction(
                        queues,
                        step,
                        adaptive_rotation
                    )
                )

                # Find what ML Adaptive selects.
                direction, rotation = choose_ml_direction(
                    queues,
                    predictions,
                    step,
                    rotation
                )

                if direction is None:
                    break

                # Compare the two decisions.
                ml_decisions_compared += 1

                if direction != adaptive_direction:
                    ml_decisions_different += 1

                # Serve the ML-selected vehicle.
                waiting_time = serve_vehicle(
                    queues[direction],
                    step
                )

                total_waiting_time += waiting_time

                maximum_wait = max(
                    maximum_wait,
                    waiting_time
                )

                total_passed += 1

        else:

            raise ValueError(
                f"Unknown controller: {controller_name}"
            )

        # ================================================
        # V5: VALIDATE NEXT-STEP QUEUE PREDICTIONS
        # ================================================

        if (
            step_predictions is not None
            and step < SIMULATION_STEPS - 1
        ):

            next_arrivals = arrival_schedule[step + 1]

            for direction in DIRECTIONS:

                predicted_queue = step_predictions[direction]

                actual_next_queue = (
                    len(queues[direction])
                    + next_arrivals[direction]
                )

                error = abs(
                    actual_next_queue - predicted_queue
                )

                prediction_absolute_errors.append(error)
                prediction_squared_errors.append(error ** 2)

        # ================================================
        # RECORD QUEUE METRICS
        # ================================================

        for direction in DIRECTIONS:

            current_length = len(queues[direction])

            cumulative_queue += current_length
            queue_observations += 1

        previous_queues = pre_arrival_queues.copy()

    # ================================================
    # FINAL WAITING VEHICLES
    # ================================================

    total_remaining = 0

    for direction in DIRECTIONS:

        for arrival_step in queues[direction]:

            waiting_time = SIMULATION_STEPS - arrival_step

            total_waiting_time += waiting_time

            maximum_wait = max(
                maximum_wait,
                waiting_time
            )

            total_remaining += 1

    # ================================================
    # CALCULATE FINAL METRICS
    # ================================================

    average_queue = (
        cumulative_queue / queue_observations
        if queue_observations else 0
    )

    average_waiting_time = (
        total_waiting_time / total_arrivals
        if total_arrivals else 0
    )

    throughput = (
        total_passed / total_arrivals * 100
        if total_arrivals else 0
    )

    prediction_mae = (
        average(prediction_absolute_errors)
        if prediction_absolute_errors else None
    )

    prediction_rmse = (
        (
            sum(prediction_squared_errors)
            / len(prediction_squared_errors)
        ) ** 0.5
        if prediction_squared_errors else None
    )

    decision_difference_pct = (
        ml_decisions_different
        / ml_decisions_compared * 100
        if ml_decisions_compared else None
    )

    return {
        "total_arrivals": total_arrivals,
        "total_passed": total_passed,
        "remaining": total_remaining,
        "throughput": throughput,
        "average_queue": average_queue,
        "maximum_queue": maximum_queue,
        "total_waiting_time": total_waiting_time,
        "average_waiting_time": average_waiting_time,
        "maximum_wait": maximum_wait,
        "prediction_mae": prediction_mae,
        "prediction_rmse": prediction_rmse,
        "ml_decisions_compared": ml_decisions_compared,
        "ml_decisions_different": ml_decisions_different,
        "decision_difference_pct": decision_difference_pct
    }


# ============================================================
# 8. STATISTICAL FUNCTIONS
# ============================================================

def average(values):

    return (
        sum(values) / len(values)
        if values else 0
    )


def standard_deviation(values):

    if len(values) < 2:
        return 0

    mean = average(values)

    variance = sum(
        (value - mean) ** 2
        for value in values
    ) / len(values)

    return variance ** 0.5


# ============================================================
# 9. BENCHMARK ENGINE
# ============================================================

def run_benchmarks():

    scenarios = [
        "normal",
        "heavy",
        "uneven",
        "bursty"
    ]

    for scenario in scenarios:

        print("\n" + "=" * 85)

        print(
            f"SCENARIO: {scenario.upper()}",
            flush=True
        )

        print("=" * 85)

        results = {

            controller: []

            for controller in CONTROLLERS
        }

        # ----------------------------------------------------
        # TEST EACH RANDOM SEED
        # ----------------------------------------------------

        for seed in range(1, NUM_SEEDS + 1):

            print(
                f"Running seed {seed}/{NUM_SEEDS}...",
                flush=True
            )

            # Same schedule for all controllers.
            schedule = generate_arrival_schedule(
                scenario,
                seed
            )

            for controller in CONTROLLERS:

                result = run_simulation(
                    controller,
                    schedule
                )

                results[controller].append(result)

        # ----------------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------------

        print("\n")

        print(
            f"{'Metric':<27}"
            f"{'Fixed':>19}"
            f"{'Adaptive V2':>19}"
            f"{'ML Adaptive':>19}"
        )

        metrics = [

            ("Average queue", "average_queue"),

            ("Maximum queue", "maximum_queue"),

            ("Average wait / vehicle", "average_waiting_time"),

            ("Maximum wait", "maximum_wait"),

            ("Total waiting time", "total_waiting_time"),

            ("Throughput (%)", "throughput"),

            ("Vehicles remaining", "remaining")
        ]

        for label, key in metrics:

            print(f"\n{label:<27}", end="")

            for controller in CONTROLLERS:

                values = [

                    result[key]

                    for result in results[controller]
                ]

                mean = average(values)

                std = standard_deviation(values)

                print(
                    f"{mean:>10.2f} ± {std:<6.2f}",
                    end=""
                )

            print()

        # ----------------------------------------------------
        # VERIFY ARRIVALS
        # ----------------------------------------------------

        arrivals = [

            result["total_arrivals"]

            for result in results["fixed"]
        ]

        print("\nSeeds tested:", NUM_SEEDS)

        print(
            "Average arrivals per simulation:",
            f"{average(arrivals):.2f}"
        )
        # ----------------------------------------------------
        # V5: ML PREDICTION AND DECISION VALIDATION
        # ----------------------------------------------------

        ml_results = results["ml"]

        prediction_maes = [
            result["prediction_mae"]
            for result in ml_results
            if result["prediction_mae"] is not None
        ]

        prediction_rmses = [
            result["prediction_rmse"]
            for result in ml_results
            if result["prediction_rmse"] is not None
        ]

        decision_percentages = [
            result["decision_difference_pct"]
            for result in ml_results
            if result["decision_difference_pct"] is not None
        ]

        print("\n" + "-" * 70)
        print("V5 - ML PREDICTION AND DECISION VALIDATION")
        print("-" * 70)

        if prediction_maes:
            print(
                f"Live prediction MAE:  "
                f"{average(prediction_maes):.3f} "
                f"+/- {standard_deviation(prediction_maes):.3f}"
            )

            print(
                f"Live prediction RMSE: "
                f"{average(prediction_rmses):.3f} "
                f"+/- {standard_deviation(prediction_rmses):.3f}"
            )

        if decision_percentages:
            print(
                f"Different decisions:  "
                f"{average(decision_percentages):.2f}% "
                f"+/- {standard_deviation(decision_percentages):.2f}%"
            )

            total_compared = sum(
                result["ml_decisions_compared"]
                for result in ml_results
            )

            total_different = sum(
                result["ml_decisions_different"]
                for result in ml_results
            )

            print(
                f"Different selections: "
                f"{total_different}/{total_compared}"
            )

        print("\nCompleted scenario:", scenario.upper())


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":

    print("SIGNALMIND V5 - STRESS TEST BENCHMARK")

    print("Simulation steps:", SIMULATION_STEPS)

    print("Random seeds per scenario:", NUM_SEEDS)

    print("Service budget per step:", TOTAL_SERVICE_BUDGET)

    print("\nStarting benchmark...\n", flush=True)

    run_benchmarks()

    print("\n" + "=" * 85)

    print("ALL BENCHMARKS COMPLETED SUCCESSFULLY")

    print("=" * 85)
