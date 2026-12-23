
SIMULATION_STEPS = 20

DIRECTIONS = ["North", "South", "East", "West"]

FIXED_CAPACITY = 3
TOTAL_SERVICE_BUDGET = 12

import random

random.seed(42)


# Generate identical traffic conditions for both controllers
def generate_arrival_schedule():
    schedule = []

    for step in range(SIMULATION_STEPS):
        arrivals = {}

        for direction in DIRECTIONS:
            arrivals[direction] = random.randint(0, 5)

        schedule.append(arrivals)

    return schedule


# Serve one vehicle and calculate its waiting time
def serve_vehicle(queue, current_step):
    vehicle = queue.pop(0)

    waiting_time = current_step - vehicle["arrival_step"]

    return waiting_time


# Fixed-time controller
def fixed_time_controller(queues, current_step):
    passed = {direction: 0 for direction in DIRECTIONS}
    waiting_times = []

    for direction in DIRECTIONS:
        for _ in range(FIXED_CAPACITY):

            if len(queues[direction]) > 0:
                wait = serve_vehicle(
                    queues[direction],
                    current_step
                )

                passed[direction] += 1
                waiting_times.append(wait)

    return passed, waiting_times


# Fair adaptive controller
def adaptive_controller(queues, current_step, state):
    passed = {direction: 0 for direction in DIRECTIONS}
    waiting_times = []

    for _ in range(TOTAL_SERVICE_BUDGET):

        # Consider only directions with waiting vehicles
        active_directions = [
            direction for direction in DIRECTIONS
            if len(queues[direction]) > 0
        ]

        if not active_directions:
            break

        # Rotate tie-breaking priority to avoid fixed direction bias
        start = state["rotation_start"]

        tie_order = (
            DIRECTIONS[start:] + DIRECTIONS[:start]
        )

        def priority(direction):
            oldest_wait = (
                current_step -
                queues[direction][0]["arrival_step"]
            )

            queue_length = len(queues[direction])

            return (
                oldest_wait,
                queue_length,
                -tie_order.index(direction)
            )

        # Highest priority goes first
        selected_direction = max(
            active_directions,
            key=priority
        )

        wait = serve_vehicle(
            queues[selected_direction],
            current_step
        )

        passed[selected_direction] += 1
        waiting_times.append(wait)

        # Next tie-breaking round starts after selected direction
        state["rotation_start"] = (
            DIRECTIONS.index(selected_direction) + 1
        ) % len(DIRECTIONS)

    return passed, waiting_times


# Run one complete simulation
def run_simulation(controller_name, arrival_schedule, controller):
    queues = {
        direction: [] for direction in DIRECTIONS
    }

    total_arrivals = 0
    total_passed = 0
    queue_observations = 0

    all_waiting_times = []

    adaptive_state = {"rotation_start": 0}

    print("\n" + "=" * 60)
    print(controller_name)
    print("=" * 60)

    for step, arrivals in enumerate(arrival_schedule):

        print("\nSimulation Step:", step + 1)

        # Add incoming vehicles
        for direction in DIRECTIONS:

            new_vehicles = arrivals[direction]

            for _ in range(new_vehicles):
                queues[direction].append({
                    "arrival_step": step
                })

            total_arrivals += new_vehicles

        # Apply the selected controller
        if controller_name == "FIXED-TIME CONTROLLER":
            passed, waiting_times = controller(
                queues, step
            )
        else:
            passed, waiting_times = controller(
                queues, step, adaptive_state
            )

        all_waiting_times.extend(waiting_times)

        # Display step results
        for direction in DIRECTIONS:

            total_passed += passed[direction]

            queue_length = len(queues[direction])
            queue_observations += queue_length

            print(
                direction,
                "| Arrivals:", arrivals[direction],
                "| Passed:", passed[direction],
                "| Waiting:", queue_length
            )

    # Calculate final metrics
    remaining = sum(
        len(queue) for queue in queues.values()
    )

    average_queue = (
        queue_observations /
        (SIMULATION_STEPS * len(DIRECTIONS))
    )

    throughput = (
        total_passed / total_arrivals * 100
        if total_arrivals > 0 else 0
    )

    average_wait = (
        sum(all_waiting_times) / len(all_waiting_times)
        if all_waiting_times else 0
    )

    maximum_wait = (
        max(all_waiting_times)
        if all_waiting_times else 0
    )

    return {
        "arrivals": total_arrivals,
        "passed": total_passed,
        "remaining": remaining,
        "average_queue": average_queue,
        "throughput": throughput,
        "average_wait": average_wait,
        "maximum_wait": maximum_wait
    }


# Generate one shared traffic schedule
arrival_schedule = generate_arrival_schedule()


# Run fixed-time simulation
fixed_results = run_simulation(
    "FIXED-TIME CONTROLLER",
    arrival_schedule,
    fixed_time_controller
)


# Run fair adaptive simulation
adaptive_results = run_simulation(
    "FAIR ADAPTIVE CONTROLLER",
    arrival_schedule,
    adaptive_controller
)


# Compare results
print("\n" + "=" * 65)
print("SIGNALMIND V2 - PERFORMANCE COMPARISON")
print("=" * 65)

print(
    f"{'Metric':<25}"
    f"{'Fixed':>18}"
    f"{'Adaptive':>18}"
)

print("-" * 61)

metrics = [
    ("Total arrivals", "arrivals"),
    ("Vehicles passed", "passed"),
    ("Vehicles remaining", "remaining"),
    ("Average queue", "average_queue"),
    ("Throughput (%)", "throughput"),
    ("Average waiting time", "average_wait"),
    ("Maximum waiting time", "maximum_wait")
]

for label, key in metrics:

    print(
        f"{label:<25}"
        f"{fixed_results[key]:>18.2f}"
        f"{adaptive_results[key]:>18.2f}"
    )

print("\nSignalMind V2 simulation completed.")
