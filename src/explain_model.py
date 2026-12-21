from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
#from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score

from feature_engineering import engineer_features
from model_utils import (
    get_temporal_features,
    chronological_split,
    scale_features,
    find_threshold
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "network_measurements_v2.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

# -----------------------------------
# Load and process dataset
# -----------------------------------

df = engineer_features(pd.read_csv(DATA_PATH))

features = get_temporal_features(df)

# -----------------------------------
# Chronological split
# -----------------------------------

train_df, val_df, test_df = chronological_split(df)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))
print("Number of features:", len(features))

y_train = train_df["is_anomaly"]
y_val = val_df["is_anomaly"]
y_test = test_df["is_anomaly"]

# -----------------------------------
# Feature scaling
# -----------------------------------

X_train, X_val, X_test, scaler = scale_features(
    train_df,
    val_df,
    test_df,
    features
)

# -----------------------------------
# Train Random Forest
# -----------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

val_scores = model.predict_proba(X_val)[:, 1]
test_scores = model.predict_proba(X_test)[:, 1]

# -----------------------------------
# Threshold optimization
# -----------------------------------

best_threshold = find_threshold(y_val, val_scores)

test_predictions = (
    test_scores >= best_threshold
).astype(int)

test_f1 = f1_score(y_test, test_predictions)
test_auc = roc_auc_score(y_test, test_scores)

print("\n--- Model Verification ---")
print(f"Threshold: {best_threshold:.4f}")
print(f"F1-Score: {test_f1:.4f}")
print(f"ROC-AUC: {test_auc:.4f}")

# -----------------------------------
# 1. Random Forest Feature Importance
# -----------------------------------

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    RESULTS_PATH / "feature_importance.csv",
    index=False
)

print("\n--- Top 15 Important Features ---")
print(importance_df.head(15).to_string(index=False))

plt.figure(figsize=(11, 8))

top_features = importance_df.head(15)

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="steelblue"
)

plt.gca().invert_yaxis()
plt.xlabel("Feature Importance")
plt.title("Random Forest - Feature Importance")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "feature_importance.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 2. Permutation Importance
# -----------------------------------

print("\nCalculating Permutation Importance...")

def threshold_f1(estimator, X, y):

    scores = estimator.predict_proba(X)[:, 1]

    predictions = (
        scores >= best_threshold
    ).astype(int)

    return f1_score(
        y,
        predictions,
        zero_division=0
    )


permutation = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=threshold_f1,
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

permutation_df = pd.DataFrame({
    "Feature": features,
    "Importance": permutation.importances_mean,
    "Std": permutation.importances_std
}).sort_values(
    "Importance",
    ascending=False
)

permutation_df.to_csv(
    RESULTS_PATH / "permutation_importance.csv",
    index=False
)

print("\n--- Top 15 Permutation Features ---")
print(permutation_df.head(15).to_string(index=False))

plt.figure(figsize=(11, 8))

top_permutation = permutation_df.head(15)

plt.barh(
    top_permutation["Feature"],
    top_permutation["Importance"],
    xerr=top_permutation["Std"],
    color="darkorange"
)

plt.gca().invert_yaxis()
plt.xlabel("Decrease in F1-Score")
plt.title("Random Forest - Permutation Importance")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "permutation_importance.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 3. SHAP Global Explanation
# -----------------------------------

print("\nCalculating SHAP values...")

rng = np.random.default_rng(42)

sample_indices = rng.choice(
    len(X_test),
    size=min(500, len(X_test)),
    replace=False
)

X_sample = X_test[sample_indices]

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_sample)

# Select anomaly class (class 1)
shap_anomaly = shap_values[:, :, 1]

# Display original feature values
shap_anomaly.data = test_df.iloc[
    sample_indices
][features].to_numpy()

shap_anomaly.feature_names = features

shap.plots.beeswarm(
    shap_anomaly,
    max_display=15,
    show=False
)

plt.title("SHAP Summary - Network Anomaly Detection")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# SHAP importance table

shap_importance = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": np.abs(
        shap_anomaly.values
    ).mean(axis=0)
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

shap_importance.to_csv(
    RESULTS_PATH / "shap_importance.csv",
    index=False
)

print("\n--- Top 15 SHAP Features ---")
print(shap_importance.head(15).to_string(index=False))

# -----------------------------------
# 4. SHAP Local Explanation
# -----------------------------------

print("\nGenerating SHAP Waterfall...")

correct_anomalies = np.flatnonzero(
    (y_test.to_numpy() == 1)
    & (test_predictions == 1)
)

if len(correct_anomalies) > 0:

    selected_index = correct_anomalies[
        np.argmax(test_scores[correct_anomalies])
    ]

    local_shap = explainer(
        X_test[selected_index:selected_index + 1]
    )

    local_anomaly = local_shap[0, :, 1]

    local_anomaly.data = test_df.iloc[
        selected_index
    ][features].to_numpy(dtype=float)

    local_anomaly.feature_names = features

    anomaly_type = test_df.iloc[
        selected_index
    ]["anomaly_type"]

    print("\n--- Selected Anomaly ---")
    print("Anomaly type:", anomaly_type)
    print(
        "Anomaly probability:",
        round(test_scores[selected_index], 4)
    )

    shap.plots.waterfall(
        local_anomaly,
        max_display=15,
        show=False
    )

    plt.title(f"SHAP Explanation - {anomaly_type}")
    plt.tight_layout()

    plt.savefig(
        RESULTS_PATH / "shap_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

else:

    print("No correctly detected anomaly found.")

print("\nExplainable AI analysis completed.")
print("Results saved to:", RESULTS_PATH)
