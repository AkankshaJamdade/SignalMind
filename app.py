
import streamlit as st
import pandas as pd

from traffic_simulator import (
    generate_arrival_schedule,
    run_simulation,
    average,
    standard_deviation,
    CONTROLLERS,
    NUM_SEEDS,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SignalMind | Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 SignalMind")

st.subheader(
    "AI-Based Adaptive Traffic Management and Optimization"
)

st.caption(
    "Experimental traffic simulation using synthetic vehicle-arrival data. "
    "Results are simulation estimates, not real-world traffic measurements."
)

st.divider()


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.title("Simulation Settings")

scenario = st.sidebar.selectbox(
    "Select traffic scenario",
    ["normal", "heavy", "uneven", "bursty"],
)

seed_count = st.sidebar.slider(
    "Number of random seeds",
    min_value=1,
    max_value=NUM_SEEDS,
    value=NUM_SEEDS,
)

run_button = st.sidebar.button(
    "Run Simulation",
    type="primary",
    use_container_width=True,
)


# --------------------------------------------------
# SIMULATION ENGINE
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def run_comparison(selected_scenario, number_of_seeds):

    results = {
        controller: []
        for controller in CONTROLLERS
    }

    for seed in range(1, number_of_seeds + 1):

        schedule = generate_arrival_schedule(
            selected_scenario,
            seed,
        )

        for controller in CONTROLLERS:

            result = run_simulation(
                controller,
                schedule,
            )

            results[controller].append(result)

    return results


# --------------------------------------------------
# RUN SIMULATION
# --------------------------------------------------

if run_button:

    try:

        with st.spinner("Running traffic simulations..."):

            results = run_comparison(
                scenario,
                seed_count,
            )

        st.session_state["results"] = results
        st.session_state["scenario"] = scenario
        st.session_state["seed_count"] = seed_count

    except Exception as error:

        st.error(f"Simulation failed: {error}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "results" in st.session_state:

    results = st.session_state["results"]

    selected_scenario = st.session_state["scenario"]

    selected_seed_count = st.session_state["seed_count"]

    st.success(
        f"Simulation completed: {selected_scenario.upper()} traffic "
        f"| Random seeds: {selected_seed_count}"
    )

    st.header("Controller Performance")

    # --------------------------------------------------
    # CALCULATE PERFORMANCE METRICS
    # --------------------------------------------------

    metric_keys = {
        "Average Queue": "average_queue",
        "Maximum Queue": "maximum_queue",
        "Average Waiting Time": "average_waiting_time",
        "Maximum Waiting Time": "maximum_wait",
        "Throughput (%)": "throughput",
        "Vehicles Remaining": "remaining",
    }

    summary = []

    for controller in CONTROLLERS:

        controller_results = results[controller]

        row = {
            "Controller": controller.upper(),
        }

        for label, key in metric_keys.items():

            values = [
                result[key]
                for result in controller_results
            ]

            row[label] = average(values)

            row[f"{label} SD"] = standard_deviation(values)

        summary.append(row)

    summary_df = pd.DataFrame(summary)

    # --------------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # --------------------------------------------------

    st.subheader("Key Performance Indicators")

    fixed = summary_df[
        summary_df["Controller"] == "FIXED"
    ].iloc[0]

    adaptive = summary_df[
        summary_df["Controller"] == "ADAPTIVE"
    ].iloc[0]

    ml = summary_df[
        summary_df["Controller"] == "ML"
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Adaptive Average Queue",
        f"{adaptive['Average Queue']:.2f}",
    )

    col2.metric(
        "ML Throughput",
        f"{ml['Throughput (%)']:.2f}%",
    )

    col3.metric(
        "Fixed-Time Average Queue",
        f"{fixed['Average Queue']:.2f}",
    )

    st.divider()

    # --------------------------------------------------
    # DETAILED PERFORMANCE TABLE
    # --------------------------------------------------

    st.subheader("Detailed Performance Comparison")

    display_df = summary_df[
        [
            "Controller",
            "Average Queue",
            "Average Queue SD",
            "Maximum Queue",
            "Maximum Queue SD",
            "Average Waiting Time",
            "Average Waiting Time SD",
            "Maximum Waiting Time",
            "Throughput (%)",
            "Vehicles Remaining",
        ]
    ].copy()

    display_df = display_df.round(2)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "SD = Standard deviation across random seeds. "
        "Lower standard deviation indicates more consistent results."
    )

    st.divider()

    # --------------------------------------------------
    # QUEUE COMPARISON
    # --------------------------------------------------

    st.header("Traffic Queue Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Queue")

        average_queue_chart = summary_df.set_index(
            "Controller"
        )[["Average Queue"]]

        st.bar_chart(average_queue_chart)

    with col2:

        st.subheader("Maximum Queue")

        maximum_queue_chart = summary_df.set_index(
            "Controller"
        )[["Maximum Queue"]]

        st.bar_chart(maximum_queue_chart)

    st.caption(
        "Queue values represent simulated vehicle counts. "
        "Lower values indicate fewer vehicles waiting on average "
        "or at the peak."
    )

    st.divider()

    # --------------------------------------------------
    # WAITING TIME COMPARISON
    # --------------------------------------------------

    st.header("Waiting Time Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Waiting Time")

        average_wait_chart = summary_df.set_index(
            "Controller"
        )[["Average Waiting Time"]]

        st.bar_chart(average_wait_chart)

    with col2:

        st.subheader("Maximum Waiting Time")

        maximum_wait_chart = summary_df.set_index(
            "Controller"
        )[["Maximum Waiting Time"]]

        st.bar_chart(maximum_wait_chart)

    st.caption(
        "Waiting-time values are measured in simulation steps, "
        "not real-world seconds."
    )

    st.divider()

    # --------------------------------------------------
    # THROUGHPUT AND REMAINING VEHICLES
    # --------------------------------------------------

    st.header("Traffic Flow Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Vehicle Throughput")

        throughput_chart = summary_df.set_index(
            "Controller"
        )[["Throughput (%)"]]

        st.bar_chart(throughput_chart)

    with col2:

        st.subheader("Vehicles Remaining")

        remaining_chart = summary_df.set_index(
            "Controller"
        )[["Vehicles Remaining"]]

        st.bar_chart(remaining_chart)

    st.caption(
        "Throughput measures the percentage of arrived vehicles "
        "served during the simulation. Remaining vehicles are "
        "those still waiting at the end."
    )

    st.divider()

    # --------------------------------------------------
    # MACHINE LEARNING VALIDATION
    # --------------------------------------------------

    st.header("Machine Learning Validation")

    ml_results = results["ml"]

    maes = [
        result["prediction_mae"]
        for result in ml_results
        if result["prediction_mae"] is not None
    ]

    rmses = [
        result["prediction_rmse"]
        for result in ml_results
        if result["prediction_rmse"] is not None
    ]

    decision_differences = [
        result["decision_difference_pct"]
        for result in ml_results
        if result["decision_difference_pct"] is not None
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Live Prediction MAE",
        f"{average(maes):.3f}" if maes else "N/A",
    )

    col2.metric(
        "Live Prediction RMSE",
        f"{average(rmses):.3f}" if rmses else "N/A",
    )

    col3.metric(
        "Different ML Selections",
        f"{average(decision_differences):.2f}%"
        if decision_differences else "N/A",
    )

    st.info(
        "Different ML selections measures how often the ML controller "
        "chooses a different direction from Adaptive V2. It does not "
        "measure how often ML makes a better decision."
    )

    st.caption(
        "Live prediction errors are operational diagnostics. "
        "They are not directly comparable to offline held-out "
        "model validation errors because the simulation and "
        "training service assumptions differ."
    )

    st.divider()

    # --------------------------------------------------
    # EXPERIMENT INFORMATION
    # --------------------------------------------------

    with st.expander("About this experiment"):

        st.markdown(
            """
            **Controllers evaluated**

            - Fixed: Uses a fixed service allocation.
            - Adaptive: Uses queue and waiting-time priorities.
            - ML: Uses predicted queue information alongside
              waiting-time and queue priorities.

            **Experimental conditions**

            - All controllers receive the same arrival schedule
              for each random seed.
            - Results are averaged across the selected seeds.
            - All experiments use synthetic traffic data.
            - Results do not establish real-world traffic performance.
            """
        )

else:

    st.info(
        "Choose a traffic scenario in the sidebar and click "
        "'Run Simulation' to view the results."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SignalMind | Artificial Intelligence + Machine Learning "
    "+ Data Structures + Traffic Simulation"
)
