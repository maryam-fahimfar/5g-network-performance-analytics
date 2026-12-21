from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
#from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

from feature_engineering import engineer_features
from model_utils import (
    get_temporal_features,
    chronological_split,
    scale_features
)

# -----------------------------------
# Configuration
# -----------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "network_measurements_v2.csv"
)

RESULTS_PATH = ROOT / "results"
RESULTS_PATH.mkdir(exist_ok=True)

RANDOM_STATE = 42

CLASSES = [
    "normal",
    "congestion",
    "interference",
    "coverage_loss"
]

DISPLAY_LABELS = [
    "Normal",
    "Congestion",
    "Interference",
    "Coverage Loss"
]


# -----------------------------------
# Load and process dataset
# -----------------------------------

df = engineer_features(pd.read_csv(DATA_PATH))

df["timestamp"] = pd.to_datetime(df["timestamp"])

features = get_temporal_features(df)

print("Number of features:", len(features))


# -----------------------------------
# Chronological split
# -----------------------------------

train_df, val_df, test_df = chronological_split(df)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))


# -----------------------------------
# Prepare features and target
# -----------------------------------
X_train, X_val, X_test, scaler = scale_features(
    train_df,
    val_df,
    test_df,
    features
)

y_train = train_df["anomaly_type"]
y_val = val_df["anomaly_type"]
y_test = test_df["anomaly_type"]

print("\n--- Training Class Distribution ---")
print(y_train.value_counts())


# -----------------------------------
# Hyperparameter optimization
# -----------------------------------

parameter_grid = [
    {
        "n_estimators": trees,
        "max_depth": depth,
        "min_samples_leaf": leaf
    }
    for trees in [200, 300]
    for depth in [10, 20, None]
    for leaf in [1, 3, 5]
]

best_model = None
best_parameters = None
best_validation_f1 = -1

optimization_results = []

print("\nOptimizing Multi-Class Random Forest...")

for parameters in parameter_grid:

    model = RandomForestClassifier(
        **parameters,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    validation_f1 = f1_score(
        y_val,
        val_predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    optimization_results.append({
        **parameters,
        "validation_macro_f1": validation_f1
    })

    print(
        f"Parameters: {parameters} | "
        f"Macro F1: {validation_f1:.4f}"
    )

    if validation_f1 > best_validation_f1:

        best_validation_f1 = validation_f1
        best_parameters = parameters
        best_model = model


print("\n--- Best Parameters ---")
print(best_parameters)

print(
    f"Best Validation Macro F1: "
    f"{best_validation_f1:.4f}"
)

pd.DataFrame(
    optimization_results
).sort_values(
    "validation_macro_f1",
    ascending=False
).to_csv(
    RESULTS_PATH / "root_cause_optimization.csv",
    index=False
)


# -----------------------------------
# Final test evaluation
# -----------------------------------

predictions = best_model.predict(X_test)

probabilities = best_model.predict_proba(X_test)

metrics = {
    "accuracy": accuracy_score(
        y_test, predictions
    ),
    "balanced_accuracy": balanced_accuracy_score(
        y_test, predictions
    ),
    "macro_precision": precision_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),
    "macro_recall": recall_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),
    "macro_f1": f1_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),
    "weighted_f1": f1_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="weighted",
        zero_division=0
    )
}

print("\n--- Root Cause Classification Metrics ---")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

pd.DataFrame(
    [metrics]
).to_csv(
    RESULTS_PATH / "root_cause_metrics.csv",
    index=False
)


# -----------------------------------
# Classification report
# -----------------------------------

print("\n--- Classification Report ---")

print(
    classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        target_names=DISPLAY_LABELS,
        zero_division=0
    )
)

report = classification_report(
    y_test,
    predictions,
    labels=CLASSES,
    target_names=DISPLAY_LABELS,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    RESULTS_PATH / "root_cause_classification_report.csv"
)


# -----------------------------------
# Confusion matrix
# -----------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=CLASSES
)

print("\n--- Confusion Matrix ---")
print(cm)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=DISPLAY_LABELS
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

ax.set_title("Network Root Cause Classification")

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "root_cause_confusion_matrix.png",
    dpi=300
)

plt.close()


# -----------------------------------
# Normalized confusion matrix
# -----------------------------------

cm_normalized = confusion_matrix(
    y_test,
    predictions,
    labels=CLASSES,
    normalize="true"
)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=DISPLAY_LABELS
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format=".2f"
)

ax.set_title(
    "Normalized Root Cause Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    RESULTS_PATH /
    "root_cause_normalized_confusion_matrix.png",
    dpi=300
)

plt.close()


# -----------------------------------
# Per-class performance
# -----------------------------------

class_metrics = report_df.loc[
    DISPLAY_LABELS,
    ["precision", "recall", "f1-score"]
]

ax = class_metrics.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75
)

ax.set_title(
    "Root Cause Classification Performance"
)

ax.set_ylabel("Score")
ax.set_xlabel("Network Condition")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "root_cause_class_performance.png",
    dpi=300
)

plt.close()


# -----------------------------------
# Feature importance
# -----------------------------------

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": best_model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    RESULTS_PATH / "root_cause_feature_importance.csv",
    index=False
)

print("\n--- Top 15 Important Features ---")

print(
    importance_df.head(15).to_string(index=False)
)

top_features = importance_df.head(15)

plt.figure(figsize=(11, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")

plt.title(
    "Root Cause Classification - Feature Importance"
)

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "root_cause_feature_importance.png",
    dpi=300
)

plt.close()


# -----------------------------------
# Save predictions
# -----------------------------------

output_df = test_df.copy()

output_df["predicted_root_cause"] = predictions

output_df["prediction_confidence"] = (
    probabilities.max(axis=1)
)

for index, class_name in enumerate(
    best_model.classes_
):

    output_df[
        f"probability_{class_name}"
    ] = probabilities[:, index]

output_df.to_csv(
    RESULTS_PATH / "root_cause_predictions.csv",
    index=False
)

print("\nRoot Cause Classification completed.")
print("Results saved to:", RESULTS_PATH)