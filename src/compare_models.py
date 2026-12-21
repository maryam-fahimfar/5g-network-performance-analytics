
from pathlib import Path
from itertools import product
from sklearn.base import clone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
)


# 1. Project paths

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# 2. Load dataset

df = pd.read_csv(DATA_PATH)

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
]

X = df[features].copy()

y = (df["anomaly_type"] != "normal").astype(int)


# 3. Split dataset: 50% / 20% / 30%

train_idx, temp_idx = train_test_split(
    df.index,
    test_size=0.5,
    random_state=42,
    stratify=y,
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.6,
    random_state=42,
    stratify=y.loc[temp_idx],
)

X_train = X.loc[train_idx]
X_val = X.loc[val_idx]
X_test = X.loc[test_idx]

y_train = y.loc[train_idx]
y_val = y.loc[val_idx]
y_test = y.loc[test_idx]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 4. Feature scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# 5. Define models

models = {
    "Isolation Forest": IsolationForest(
        n_estimators=300,
        max_samples=256,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    ),

    "Local Outlier Factor": LocalOutlierFactor(
        n_neighbors=35,
        novelty=True,
        n_jobs=-1,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}


# 6. Threshold optimization

def find_best_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)

    return thresholds[best_index]


# 7. Train and evaluate models

results = []
detection_rates = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "Random Forest":

        model.fit(X_train_scaled, y_train)

        val_scores = model.predict_proba(
            X_val_scaled
        )[:, 1]

        test_scores = model.predict_proba(
            X_test_scaled
        )[:, 1]

    elif name == "Isolation Forest":
        best_f1 = -1
        for trees, samples, fraction in product([100, 200, 300], [128, 256, 512], [0.75, 1.0]):
            candidate = clone(model).set_params(n_estimators=trees, max_samples=samples, max_features=fraction)
            candidate.fit(X_train_scaled)
            scores = -candidate.score_samples(X_val_scaled)
            cutoff = find_best_threshold(y_val, scores)
            score = f1_score(y_val, scores >= cutoff, zero_division=0)
            if score > best_f1:
                best_f1, best_model = score, candidate
        model = best_model
        print("Best Isolation Forest parameters:", model.get_params())
        val_scores = -model.score_samples(X_val_scaled)
        test_scores = -model.score_samples(X_test_scaled)

    else:

        model.fit(X_train_scaled)

        val_scores = -model.score_samples(
            X_val_scaled
        )

        test_scores = -model.score_samples(
            X_test_scaled
        )

    threshold = find_best_threshold(
        y_val, val_scores
    )

    predictions = (
        test_scores >= threshold
    ).astype(int)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, test_scores
        ),
        "Threshold": threshold,
    })

    evaluation = pd.DataFrame({
        "anomaly_type": df.loc[
            test_idx, "anomaly_type"
        ].to_numpy(),
        "prediction": predictions,
    })

    detection_rates[name] = (
        evaluation.groupby("anomaly_type")
        ["prediction"].mean()
    )


# 8. Save comparison results

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "F1-Score", ascending=False
)

print("\n--- Model Comparison ---")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    RESULTS_PATH / "model_comparison.csv",
    index=False,
)

rates = pd.DataFrame(detection_rates)

print("\n--- Detection Rate by Anomaly Type ---")
print(rates.round(4))

rates.to_csv(
    RESULTS_PATH / "anomaly_type_comparison.csv"
)


# 9. Visualize model performance

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
]

ax = comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8,
)

ax.set_title("Machine Learning Model Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "model_comparison.png",
    dpi=300,
)

plt.show()


# 10. Visualize anomaly detection rates

ax = rates.plot(
    kind="bar",
    figsize=(12, 6),
)

ax.set_title("Detection Rate by Anomaly Type")
ax.set_ylabel("Detection Rate")
ax.set_xlabel("Anomaly Type")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "anomaly_type_comparison.png",
    dpi=300,
)

plt.show()
