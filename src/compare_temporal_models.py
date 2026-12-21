from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
#from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from feature_engineering import engineer_features
from model_utils import (
    get_static_features,
    get_temporal_features,
    chronological_split,
    scale_features,
    find_threshold
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements_v2.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

# Load and process dataset
df = engineer_features(pd.read_csv(DATA_PATH))

# -----------------------------------
# Feature sets
# -----------------------------------

static_features = get_static_features()
temporal_features = get_temporal_features(df)

feature_sets = {
    "Static": static_features,
    "Temporal": temporal_features
}

# -----------------------------------
# Chronological split
# -----------------------------------

train_df, val_df, test_df = chronological_split(df)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))

y_train = train_df["is_anomaly"]
y_val = val_df["is_anomaly"]
y_test = test_df["is_anomaly"]


# -----------------------------------
# Model comparison
# -----------------------------------

results = []
detection_results = []

for feature_name, features in feature_sets.items():

    print(f"\n--- {feature_name} Features ---")
    print("Number of features:", len(features))

    X_train, X_val, X_test, scaler = scale_features(
        train_df,
        val_df,
        test_df,
        features
    )

    models = {
        "Isolation Forest": IsolationForest(
            n_estimators=300,
            max_samples=256,
            contamination="auto",
            random_state=42,
            n_jobs=-1
        ),

        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=20,
            novelty=True,
            n_jobs=-1
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        if model_name == "Random Forest":

            model.fit(X_train, y_train)

            val_scores = model.predict_proba(X_val)[:, 1]
            test_scores = model.predict_proba(X_test)[:, 1]

        else:

            model.fit(X_train)

            val_scores = -model.score_samples(X_val)
            test_scores = -model.score_samples(X_test)

        threshold = find_threshold(y_val, val_scores)

        predictions = (
            test_scores >= threshold
        ).astype(int)

        # Save temporal Random Forest predictions
        if (
            feature_name == "Temporal"
            and model_name == "Random Forest"
        ):

            prediction_df = test_df.copy()

            prediction_df["anomaly_probability"] = test_scores

            prediction_df["predicted_anomaly"] = predictions

            prediction_df["decision_threshold"] = threshold

            prediction_df["prediction_status"] = np.select(
                [
                    (y_test == 1) & (predictions == 1),
                    (y_test == 0) & (predictions == 0),
                    (y_test == 0) & (predictions == 1),
                    (y_test == 1) & (predictions == 0)
                ],
                [
                    "True Positive",
                    "True Negative",
                    "False Positive",
                    "False Negative"
                ],
                default="Unknown"
            )

            prediction_df.to_csv(
                RESULTS_PATH / "temporal_anomaly_predictions.csv",
                index=False
            )

            print(
                "Temporal Random Forest predictions saved."
            )



        results.append({
            "Feature Set": feature_name,
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, test_scores),
            "Threshold": threshold
        })

        evaluation = test_df[["anomaly_type"]].copy()

        evaluation["predicted_anomaly"] = predictions

        rates = evaluation.groupby(
            "anomaly_type"
        )["predicted_anomaly"].mean()

        for anomaly_type, rate in rates.items():

            detection_results.append({
                "Feature Set": feature_name,
                "Model": model_name,
                "Anomaly Type": anomaly_type,
                "Detection Rate": rate
            })

# -----------------------------------
# Save results
# -----------------------------------

results_df = pd.DataFrame(results)

detection_df = pd.DataFrame(detection_results)

results_df.to_csv(
    RESULTS_PATH / "temporal_model_comparison.csv",
    index=False
)

detection_df.to_csv(
    RESULTS_PATH / "temporal_detection_rates.csv",
    index=False
)

print("\n--- Model Comparison ---")
print(results_df.round(4).to_string(index=False))

print("\n--- Detection Rate by Anomaly Type ---")
print(detection_df.round(4).to_string(index=False))

# -----------------------------------
# F1-score visualization
# -----------------------------------

comparison = results_df.pivot(
    index="Model",
    columns="Feature Set",
    values="F1-Score"
)

comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "darkorange"]
)

plt.title("Static vs Temporal Feature Comparison")
plt.ylabel("F1-Score")
plt.xlabel("Machine Learning Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "temporal_feature_comparison.png",
    dpi=300
)

# -----------------------------------
# Coverage loss visualization
# -----------------------------------

coverage = detection_df[
    detection_df["Anomaly Type"] == "coverage_loss"
]

coverage_comparison = coverage.pivot(
    index="Model",
    columns="Feature Set",
    values="Detection Rate"
)

coverage_comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "darkorange"]
)

plt.title("Coverage Loss Detection: Static vs Temporal")
plt.ylabel("Detection Rate")
plt.xlabel("Machine Learning Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "coverage_loss_comparison.png",
    dpi=300
)

plt.show()