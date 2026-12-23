
import csv
import random

# Dataset configuration
NUM_SIMULATIONS = 150
STEPS_PER_SIMULATION = 120

DIRECTIONS = ["North", "South", "East", "West"]

OUTPUT_FILE = "traffic_dataset.csv"

random.seed(42)


# Different traffic demand patterns
def get_traffic_period(step):
    position = step % 120

    if 30 <= position < 60:
        return "Rush Hour"

    elif 90 <= position < 120:
        return "Low Traffic"

    return "Normal"


# Generate arrivals based on traffic conditions
def generate_arrivals(period):
    if period == "Rush Hour":
        return random.randint(2, 7)

    elif period == "Low Traffic":
        return random.randint(0, 1)

    return random.randint(0, 3)


# Generate one simulation for one direction
def generate_direction_data(simulation_id, direction):
    queue = 0

    queue_before = []
    queue_after = []
    arrivals_list = []
    service_list = []
    periods = []

    # Generate traffic for all simulation steps
    for step in range(STEPS_PER_SIMULATION):

        period = get_traffic_period(step)

        arrivals = generate_arrivals(period)

        # Vehicles that can pass during this step
        service_capacity = random.randint(2, 5)

        current_queue = queue

        remaining_queue = max(
            0,
            current_queue + arrivals - service_capacity
        )

        queue_before.append(current_queue)
        queue_after.append(remaining_queue)
        arrivals_list.append(arrivals)
        service_list.append(service_capacity)
        periods.append(period)

        queue = remaining_queue

    # Create ML training records
    records = []

    for step in range(STEPS_PER_SIMULATION - 1):

        previous_queue = (
            queue_before[step - 1]
            if step > 0
            else queue_before[step]
        )

        # Average arrivals over the latest three steps
        recent_arrivals = arrivals_list[
            max(0, step - 2):step + 1
        ]

        average_recent_arrivals = (
            sum(recent_arrivals) / len(recent_arrivals)
        )

        # Predict queue before service in the next step
        next_queue = (
            queue_after[step] + arrivals_list[step + 1]
        )

        record = {
            "simulation_id": simulation_id,
            "direction": direction,
            "step": step,
            "current_queue": queue_before[step],
            "previous_queue": previous_queue,
            "current_arrivals": arrivals_list[step],
            "average_recent_arrivals": round(
                average_recent_arrivals, 2
            ),
            "service_capacity": service_list[step],
            "traffic_period": periods[step],
            "next_queue": next_queue
        }

        records.append(record)

    return records


# Generate the complete dataset
def generate_dataset():

    all_records = []

    for simulation_id in range(1, NUM_SIMULATIONS + 1):

        for direction in DIRECTIONS:

            records = generate_direction_data(
                simulation_id,
                direction
            )

            all_records.extend(records)

    # Save records to CSV
    with open(
        OUTPUT_FILE,
        mode="w",
        newline=""
    ) as file:

        fieldnames = list(all_records[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_records)

    print("\nSIGNALMIND - DATASET GENERATION")
    print("=" * 45)

    print("Number of simulations:", NUM_SIMULATIONS)
    print("Directions:", len(DIRECTIONS))
    print("Steps per simulation:", STEPS_PER_SIMULATION)
    print("Total dataset records:", len(all_records))

    print("\nDataset saved successfully!")
    print("File:", OUTPUT_FILE)

    print("\nFirst five records:")

    for record in all_records[:5]:
        print(record)


# Start dataset generation
if __name__ == "__main__":
    generate_dataset()
