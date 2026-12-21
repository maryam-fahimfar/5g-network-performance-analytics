from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# -----------------------------------
# Feature Engineering
# -----------------------------------

df["spectral_efficiency"] = (
    df["dl_throughput_mbps"]
    / df["bandwidth_mhz"]
)

sinr_linear = 10 ** (df["sinr_db"] / 10)

df["theoretical_capacity"] = (
    df["bandwidth_mhz"]
    * np.log2(1 + sinr_linear)
)

df["capacity_utilization"] = (
    df["dl_throughput_mbps"]
    / df["theoretical_capacity"].clip(lower=0.001)
)

df["expected_sinr"] = (
    12
    + 0.4 * (df["rsrp_dbm"] + 95)
    - 5 * df["network_load"]
)

df["sinr_residual"] = (
    df["sinr_db"] - df["expected_sinr"]
)

df["latency_excess"] = (
    df["latency_ms"]
    - np.where(df["network_type"] == "LTE", 30, 15)
)

features = [
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "network_load",
    "spectral_efficiency",
    "latency_excess",
    "capacity_utilization",
    "sinr_residual"
]

# -----------------------------------
# Train / Validation / Test Split
# -----------------------------------

train_val_df, test_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=2 / 7,
    random_state=42
)

test_df = test_df.copy()

X_train = train_df[features]
X_val = val_df[features]
X_test = test_df[features]

y_val = val_df["is_anomaly"]
y_test = test_df["is_anomaly"]

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))

# -----------------------------------
# Hyperparameter Tuning
# -----------------------------------

best_f1 = -1
best_model = None
best_threshold = None
best_params = None

experiment_results = []

for n_estimators, max_samples, max_features in product(
    [100, 200, 300],
    [128, 256, 512],
    [0.75, 1.0]
):

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    val_scores = -model.score_samples(X_val)

    thresholds = np.quantile(
        val_scores,
        np.linspace(0.75, 0.98, 50)
    )

    for threshold in thresholds:

        val_pred = (
            val_scores >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            val_pred,
            zero_division=0
        )

        experiment_results.append({
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "max_features": max_features,
            "threshold": threshold,
            "validation_f1": score
        })

        if score > best_f1:

            best_f1 = score
            best_model = model
            best_threshold = threshold

            best_params = {
                "n_estimators": n_estimators,
                "max_samples": max_samples,
                "max_features": max_features
            }

    print(
        f"Completed: trees={n_estimators}, "
        f"samples={max_samples}, "
        f"features={max_features}"
    )

# Save optimization experiments
pd.DataFrame(experiment_results).to_csv(
    RESULTS_PATH / "optimization_results.csv",
    index=False
)

print("\n--- Best Parameters ---")
print(best_params)

print("\nBest Validation F1:", round(best_f1, 4))
print("Best Threshold:", round(best_threshold, 4))

# -----------------------------------
# Final Test Evaluation
# -----------------------------------

test_scores = -best_model.score_samples(X_test)

y_pred = (
    test_scores >= best_threshold
).astype(int)

test_df["predicted_anomaly"] = y_pred
test_df["anomaly_score"] = test_scores

print("\n--- Optimized Classification Report ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Anomaly"],
    zero_division=0
))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_scores)
}

print("\n--- Optimized Model Metrics ---")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\n--- Detection Rate by Anomaly Type ---")

print(
    test_df.groupby("anomaly_type")
    ["predicted_anomaly"].mean().round(3)
)

# Save results
test_df.to_csv(
    RESULTS_PATH / "optimized_predictions.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    RESULTS_PATH / "optimized_metrics.csv",
    index=False
)

# -----------------------------------
# Confusion Matrix Visualization
# -----------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Normal", "Anomaly"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Optimized Isolation Forest")

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "optimized_confusion_matrix.png",
    dpi=300
)

plt.show()
