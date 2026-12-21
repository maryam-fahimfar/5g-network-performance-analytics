from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Normalize throughput by channel bandwidth
df["spectral_efficiency"] = (
    df["dl_throughput_mbps"]
    / df["bandwidth_mhz"]
)

# Select input features
features = [
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "network_load",
    "spectral_efficiency",
    "latency_ms"
]

# Split training and testing data
train_df, test_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42
)

test_df = test_df.copy()

X_train = train_df[features]
X_test = test_df[features]

# Ground-truth labels for evaluation only
y_test = test_df["is_anomaly"]

# Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

# Predict anomalies
predictions = model.predict(X_test)

# Convert predictions:
# -1 = anomaly, 1 = normal
y_pred = (predictions == -1).astype(int)

# Higher score means more anomalous
anomaly_scores = -model.score_samples(X_test)

# Save predictions
test_df["predicted_anomaly"] = y_pred
test_df["anomaly_score"] = anomaly_scores

# Evaluate model
print("\n--- Classification Report ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Anomaly"],
    zero_division=0
))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- ROC-AUC Score ---")
print(round(
    roc_auc_score(y_test, anomaly_scores),
    4
))

# Detection rate by anomaly type
print("\n--- Detection Rate by Anomaly Type ---")

print(
    test_df.groupby("anomaly_type")
    ["predicted_anomaly"].mean().round(3)
)

# Save results
test_df.to_csv(
    RESULTS_PATH / "anomaly_predictions.csv",
    index=False
)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Normal", "Anomaly"],
    cmap="Blues",
    ax=ax
)

ax.set_title("Isolation Forest - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "confusion_matrix.png",
    dpi=300
)

plt.show()