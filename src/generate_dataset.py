import numpy as np
import pandas as pd
from pathlib import Path


def generate_dataset(n_samples=20000, seed=42):
    """Generate synthetic, temporally correlated cell-level observations."""
    rng = np.random.default_rng(seed)
    n_cells = 20
    frames = []
    for cell in range(1, n_cells + 1):
        n = n_samples // n_cells + int(cell <= n_samples % n_cells)
        if not n:
            continue
        tech = "LTE" if cell <= 10 else "5G NR"
        bandwidth = 20 if tech == "LTE" else 100
        base_rsrp = rng.uniform(-115, -80)
        base_load = rng.uniform(0.2, 0.65)
        shadow = np.zeros(n)
        load_noise = np.zeros(n)
        for t in range(1, n):
            shadow[t] = 0.97 * shadow[t-1] + rng.normal(0, 0.8)
            load_noise[t] = 0.96 * load_noise[t-1] + rng.normal(0, 0.025)
        rsrp = base_rsrp + shadow + rng.normal(0, 1.5, n)
        load = np.clip(base_load + load_noise, 0.05, 0.98)
        labels = np.full(n, "normal", dtype="U20")
        interference = np.zeros(n)
        # Non-overlapping events with variable duration and severity.
        t = 30
        while t < n:
            if rng.random() < 0.008:
                kind = rng.choice(["interference", "congestion", "coverage_loss"],
                                  p=[0.4, 0.4, 0.2])
                duration = int(rng.integers(8, 26))
                end = min(t + duration, n)
                k = end - t
                envelope = np.minimum(1, np.minimum(np.arange(1, k+1),
                                                     np.arange(k, 0, -1)) / 3)
                labels[t:end] = kind
                if kind == "coverage_loss":
                    rsrp[t:end] -= rng.uniform(8, 25) * envelope
                elif kind == "congestion":
                    load[t:end] += (rng.uniform(0.85, 0.99) - load[t:end]) * envelope
                else:
                    interference[t:end] = rng.uniform(6, 20) * envelope
                t = end + 10
            else:
                t += 1
        rsrp = np.clip(rsrp, -145, -65)
        rsrq = np.clip(-10 + 0.15*(rsrp+95) - 4*load
                       - 0.3*interference + rng.normal(0, 2, n), -25, -3)
        sinr = np.clip(12 + 0.4*(rsrp+95) - 5*load
                       - interference + rng.normal(0, 4, n), -20, 35)
        linear = 10 ** (sinr / 10)
        throughput = rng.uniform(0.35, 0.65, n) * bandwidth * np.log2(1+linear) * (1-0.85*load)
        latency = np.clip((30 if tech == "LTE" else 15) + 100/(1+linear)
                          + 50*load**3 + rng.normal(0, 4, n), 5, 250)
        frames.append(pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="s"),
            "network_type": tech, "cell_id": cell, "bandwidth_mhz": bandwidth,
            "network_load": load.round(3), "rsrp_dbm": rsrp.round(2),
            "rsrq_db": rsrq.round(2), "sinr_db": sinr.round(2),
            "dl_throughput_mbps": throughput.round(2), "latency_ms": latency.round(2),
            "anomaly_type": labels, "is_anomaly": (labels != "normal").astype(int)
        }))
    return pd.concat(frames, ignore_index=True).sort_values(
        ["timestamp", "cell_id"]).reset_index(drop=True)


if __name__ == "__main__":
    dataset = generate_dataset()
    output_path = Path(__file__).resolve().parents[1] / "data" / "network_measurements_v2.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    print("Temporal synthetic dataset generated successfully.")
    print("Saved to:", output_path)
    print("Number of samples:", len(dataset))
    print("Number of features:", len(dataset.columns))
    print("\n--- Anomaly Distribution ---")
    print(dataset["anomaly_type"].value_counts())
    print(dataset.head())
