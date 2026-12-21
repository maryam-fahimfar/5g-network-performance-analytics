
"""Shared utilities for network performance modeling."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score


RANDOM_STATE = 42

TRAIN_RATIO = 0.50
VALIDATION_END_RATIO = 0.70
GAP_SECONDS = 10

STATIC_FEATURES = [
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "network_load",
    "bandwidth_mhz",
    "dl_throughput_mbps",
    "latency_ms",
    "spectral_efficiency",
    "capacity_utilization",
    "latency_excess"
]

TEMPORAL_SUFFIXES = (
    "_change",
    "_rolling_mean",
    "_rolling_std",
    "_deviation"
)


def get_static_features():
    """Return the static model features."""
    return STATIC_FEATURES.copy()


def get_temporal_features(df):
    """Return static and temporal model features."""

    return get_static_features() + [
        column for column in df.columns
        if column.endswith(TEMPORAL_SUFFIXES)
    ]


def chronological_split(
    df,
    train_ratio=TRAIN_RATIO,
    validation_end_ratio=VALIDATION_END_RATIO,
    gap_seconds=GAP_SECONDS
):
    """Split observations chronologically with temporal gaps."""

    timestamps = np.sort(
        df["timestamp"].unique()
    )

    train_end = timestamps[
        int(len(timestamps) * train_ratio)
    ]

    val_end = timestamps[
        int(len(timestamps) * validation_end_ratio)
    ]

    gap = pd.Timedelta(seconds=gap_seconds)

    train_df = df[
        df["timestamp"] < train_end
    ].copy()

    val_df = df[
        (df["timestamp"] >= train_end + gap)
        & (df["timestamp"] < val_end)
    ].copy()

    test_df = df[
        df["timestamp"] >= val_end + gap
    ].copy()

    return train_df, val_df, test_df


def scale_features(
    train_df,
    val_df,
    test_df,
    features
):
    """Fit the scaler only on training observations."""

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train_df[features]
    )

    X_val = scaler.transform(
        val_df[features]
    )

    X_test = scaler.transform(
        test_df[features]
    )

    return X_train, X_val, X_test, scaler


def find_threshold(y_true, scores):
    """Select a binary decision threshold using F1-score."""

    thresholds = np.quantile(
        scores,
        np.linspace(0.01, 0.99, 200)
    )

    best_f1 = -1
    best_threshold = None

    for threshold in thresholds:

        predictions = (
            scores >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold
