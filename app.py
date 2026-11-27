
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="STOCHASTOCK-PSX",
    page_icon="📈",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD HISTORICAL OGDC DATA
# --------------------------------------------------

data_path = Path(__file__).parent / "data" / "OGDC-1d.csv"

if not data_path.exists():
    st.error("OGDC-1d.csv file not found inside the data folder.")
    st.stop()

df = pd.read_csv(data_path)

df.columns = df.columns.str.strip().str.lower()

if "close" not in df.columns:
    st.error("The CSV file does not contain a 'close' column.")
    st.stop()

df["close"] = pd.to_numeric(df["close"], errors="coerce")
df = df.dropna(subset=["close"])
df = df[df["close"] > 0]

if len(df) < 2:
    st.error("Not enough valid closing prices.")
    st.stop()

# --------------------------------------------------
# 3. CALCULATE HISTORICAL PARAMETERS
# --------------------------------------------------

df["log_return"] = np.log(
    df["close"] / df["close"].shift(1)
)

sigma = df["log_return"].std() * np.sqrt(252)

mu = (
    df["log_return"].mean() * 252
    + 0.5 * sigma**2
)

historical_S0 = df["close"].iloc[-1]

# --------------------------------------------------
# 4. APPLICATION HEADING
# --------------------------------------------------

st.title("STOCHASTOCK-PSX")

st.subheader("Stock Price Scenario Simulator")

st.write(
    "An interactive platform for generating "
    "hypothetical OGDC stock-price scenarios "
    "using Geometric Brownian Motion (GBM)."
)

# --------------------------------------------------
# 5. HISTORICAL DATA SUMMARY
# --------------------------------------------------

st.header("Historical OGDC Data")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Latest Closing Price",
    f"Rs. {historical_S0:.2f}"
)

col2.metric(
    "Historical Annual Drift",
    f"{mu:.2%}"
)

col3.metric(
    "Historical Annual Volatility",
    f"{sigma:.2%}"
)

st.write("Historical observations:", len(df))

# --------------------------------------------------
# 6. SIDEBAR: SIMULATION SETTINGS
# --------------------------------------------------

st.sidebar.header("Simulation Settings")

S0 = st.sidebar.number_input(
    "Starting Stock Price (Rs.)",
    min_value=1.0,
    value=float(historical_S0),
    step=1.0
)

mu = st.sidebar.number_input(
    "Annual Drift",
    min_value=-1.0,
    max_value=1.0,
    value=float(mu),
    step=0.01,
    format="%.4f"
)

sigma = st.sidebar.number_input(
    "Annual Volatility",
    min_value=0.0,
    max_value=2.0,
    value=float(sigma),
    step=0.01,
    format="%.4f"
)

T = st.sidebar.slider(
    "Simulation Period (Years)",
    min_value=1,
    max_value=5,
    value=1
)

n_simulations = st.sidebar.selectbox(
    "Number of Simulations",
    [100, 500, 1000, 2000, 5000],
    index=2
)

# --------------------------------------------------
# 7. SELECTED SIMULATION PARAMETERS
# --------------------------------------------------

st.header("Selected Simulation Parameters")

col1, col2, col3 = st.columns(3)

col1.metric("Starting Price", f"Rs. {S0:.2f}")
col2.metric("Annual Drift", f"{mu:.2%}")
col3.metric("Annual Volatility", f"{sigma:.2%}")

st.write("Simulation Period:", T, "Year(s)")
st.write("Number of Simulations:", n_simulations)

# --------------------------------------------------
# 8. MONTE CARLO SIMULATION
# --------------------------------------------------

if st.button("Run Monte Carlo Simulation", type="primary"):

    n_steps = 252 * T
    dt = T / n_steps

    np.random.seed(42)

    Z = np.random.normal(
        0, 1,
        (n_steps, n_simulations)
    )

    S = np.zeros((n_steps + 1, n_simulations))

    S[0, :] = S0

    for i in range(n_steps):

        S[i + 1, :] = S[i, :] * np.exp(
            (mu - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z[i, :]
        )

    # --------------------------------------------------
    # 9. CALCULATE SIMULATION RESULTS
    # --------------------------------------------------

    lower_bound = np.percentile(S, 5, axis=1)
    median_path = np.percentile(S, 50, axis=1)
    upper_bound = np.percentile(S, 95, axis=1)

    final_prices = S[-1, :]

    mean_final = np.mean(final_prices)
    median_final = np.median(final_prices)
    std_final = np.std(final_prices)

    below_start = np.mean(final_prices < S0) * 100

    final_5th = np.percentile(final_prices, 5)
    final_95th = np.percentile(final_prices, 95)

    # --------------------------------------------------
    # 10. RISK ANALYSIS CALCULATIONS
    # --------------------------------------------------

    expected_price_change = (
        (mean_final - S0) / S0
    ) * 100

    best_price = np.max(final_prices)
    worst_price = np.min(final_prices)

    # --------------------------------------------------
    # 11. DISPLAY SIMULATION RESULTS
    # --------------------------------------------------

    st.header("Simulation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Mean Final Price",
        f"Rs. {mean_final:.2f}"
    )

    col2.metric(
        "Median Final Price",
        f"Rs. {median_final:.2f}"
    )

    col3.metric(
        "Final Price Std. Dev.",
        f"Rs. {std_final:.2f}"
    )

    col4.metric(
        "Simulated Loss Percentage",
        f"{below_start:.2f}%"
    )

    # --------------------------------------------------
    # 12. RISK ANALYSIS DASHBOARD
    # --------------------------------------------------

    st.header("Risk Analysis Dashboard")

    col1, col2 = st.columns(2)

    col1.metric(
        "Expected Price Change",
        f"{expected_price_change:+.2f}%"
    )

    col2.metric(
        "Simulated Loss Percentage",
        f"{below_start:.2f}%"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Best Simulated Final Price",
        f"Rs. {best_price:.2f}"
    )

    col4.metric(
        "Worst Simulated Final Price",
        f"Rs. {worst_price:.2f}"
    )

    # --------------------------------------------------
    # 13. FINAL PRICE RISK RANGE
    # --------------------------------------------------

    st.subheader("Final Price Risk Range")

    col1, col2 = st.columns(2)

    col1.metric(
        "5th Percentile",
        f"Rs. {final_5th:.2f}"
    )

    col2.metric(
        "95th Percentile",
        f"Rs. {final_95th:.2f}"
    )

    st.info(
        "The 5th and 95th percentiles represent "
        "the central 90% of simulated final prices. "
        "They are not guaranteed market-price limits."
    )

    # --------------------------------------------------
    # 14. SIMULATED STOCK PRICE PATHS
    # --------------------------------------------------

    st.subheader("Simulated Stock Price Paths")

    time = np.linspace(0, T, n_steps + 1)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(n_simulations):
        ax.plot(
            time,
            S[:, i],
            alpha=0.08,
            linewidth=0.7
        )

    ax.plot(
        time,
        median_path,
        linewidth=2,
        label="Median Path"
    )

    ax.axhline(
        S0,
        linestyle="--",
        label="Starting Price"
    )

    ax.set_title("OGDC Monte Carlo Stock Price Simulation")
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Stock Price (Rs.)")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------
    # 15. PERCENTILE RANGE GRAPH
    # --------------------------------------------------

    st.subheader("Median Price and 5th–95th Percentile Range")

    fig2, ax2 = plt.subplots(figsize=(12, 6))

    ax2.plot(time, median_path, label="Median Price")

    ax2.plot(
        time,
        lower_bound,
        linestyle="--",
        label="5th Percentile"
    )

    ax2.plot(
        time,
        upper_bound,
        linestyle="--",
        label="95th Percentile"
    )

    ax2.fill_between(
        time,
        lower_bound,
        upper_bound,
        alpha=0.2
    )

    ax2.set_xlabel("Time (Years)")
    ax2.set_ylabel("Stock Price (Rs.)")
    ax2.set_title("OGDC Simulated Price Range")
    ax2.legend()
    ax2.grid(True)

    st.pyplot(fig2)
    plt.close(fig2)

    # --------------------------------------------------
    # 16. FINAL PRICE DISTRIBUTION
    # --------------------------------------------------

    st.subheader("Distribution of Final Simulated Prices")

    fig3, ax3 = plt.subplots(figsize=(12, 5))

    ax3.hist(
        final_prices,
        bins=40,
        edgecolor="black",
        alpha=0.7
    )

    ax3.set_xlabel("Final Stock Price (Rs.)")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Final Price Distribution")
    ax3.grid(axis="y", alpha=0.3)

    st.pyplot(fig3)
    plt.close(fig3)

    # --------------------------------------------------
    # 17. IMPORTANT NOTICE
    # --------------------------------------------------

    st.warning(
        "These are hypothetical model-generated scenarios. "
        "They are not guaranteed future stock prices "
        "or investment recommendations."
    )
