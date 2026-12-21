from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements_v2.csv"


def engineer_features(df, window=10):

    df = df.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(
        ["cell_id", "timestamp"]
    ).reset_index(drop=True)

    # Physical network features
    df["spectral_efficiency"] = (
        df["dl_throughput_mbps"] / df["bandwidth_mhz"]
    )

    sinr_linear = 10 ** (df["sinr_db"] / 10)

    df["theoretical_capacity"] = (
        df["bandwidth_mhz"] * np.log2(1 + sinr_linear)
    )

    df["capacity_utilization"] = (
        df["dl_throughput_mbps"]
        / df["theoretical_capacity"].clip(lower=0.001)
    )

    df["latency_excess"] = (
        df["latency_ms"]
        - np.where(df["network_type"] == "LTE", 30, 15)
    )

    # Temporal features for each cell
    metrics = [
        "rsrp_dbm",
        "rsrq_db",
        "sinr_db",
        "network_load",
        "dl_throughput_mbps",
        "latency_ms"
    ]

    for metric in metrics:

        grouped = df.groupby("cell_id")[metric]

        # Change compared with previous measurement
        df[f"{metric}_change"] = grouped.diff()

        # Historical rolling mean
        df[f"{metric}_rolling_mean"] = grouped.transform(
            lambda x: x.shift(1).rolling(
                window=window,
                min_periods=window
            ).mean()
        )

        # Historical rolling standard deviation
        df[f"{metric}_rolling_std"] = grouped.transform(
            lambda x: x.shift(1).rolling(
                window=window,
                min_periods=window
            ).std()
        )

        # Deviation from historical behavior
        df[f"{metric}_deviation"] = (
            df[metric] - df[f"{metric}_rolling_mean"]
        )

    # Remove samples without sufficient history
    df = df.dropna().reset_index(drop=True)

    return df


if __name__ == "__main__":

    dataset = pd.read_csv(DATA_PATH)

    processed = engineer_features(dataset)

    print("\n--- Feature Engineering Completed ---")

    print("Original samples:", len(dataset))
    print("Processed samples:", len(processed))
    print("Original columns:", len(dataset.columns))
    print("Processed columns:", len(processed.columns))

    print("\n--- Available Columns ---")

    for column in processed.columns:
        print(column)

    print("\n--- Dataset Preview ---")
    print(processed.head())