from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

# Dataset overview
print("\n--- Dataset Overview ---")
print(df.shape)
print(df.info())

# Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Descriptive statistics
print("\n--- Descriptive Statistics ---")
print(df.describe())

# Compare LTE and 5G
metrics = [
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "dl_throughput_mbps",
    "latency_ms"
]

summary = df.groupby("network_type")[metrics].mean()

print("\n--- LTE vs 5G Comparison ---")
print(summary.round(2))

summary.round(2).to_csv(
    RESULTS_PATH / "network_summary.csv"
)

# Correlation analysis
correlation = df[metrics].corr()

print("\n--- Correlation Matrix ---")
print(correlation.round(2))

correlation.to_csv(
    RESULTS_PATH / "correlation_matrix.csv"
)

# SINR vs Throughput
plt.figure(figsize=(10, 6))

for technology in ["LTE", "5G NR"]:

    subset = df[df["network_type"] == technology]

    plt.scatter(
        subset["sinr_db"],
        subset["dl_throughput_mbps"],
        alpha=0.4,
        s=10,
        label=technology
    )

plt.xlabel("SINR (dB)")
plt.ylabel("Downlink Throughput (Mbps)")
plt.title("SINR vs Downlink Throughput")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "sinr_vs_throughput.png",
    dpi=300
)

plt.show()