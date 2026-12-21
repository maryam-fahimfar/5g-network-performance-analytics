
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_dataset import generate_dataset
from feature_engineering import engineer_features


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_samples=20000, seed=42)


def test_future_data_does_not_affect_past(dataset):
    cutoff = dataset["timestamp"].sort_values().unique()[500]

    original = engineer_features(dataset)

    modified = dataset.copy(deep=True)

    future_mask = modified["timestamp"] > cutoff

    modified.loc[future_mask, "rsrp_dbm"] -= 30
    modified.loc[future_mask, "sinr_db"] -= 15
    modified.loc[future_mask, "network_load"] = 0.99
    modified.loc[future_mask, "latency_ms"] += 100

    changed = engineer_features(modified)

    original_past = original[
        original["timestamp"] <= cutoff
    ].reset_index(drop=True)

    changed_past = changed[
        changed["timestamp"] <= cutoff
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_past,
        changed_past
    )


def test_cell_independence(dataset):
    original = engineer_features(dataset)

    modified = dataset.copy(deep=True)

    modified.loc[
        modified["cell_id"] == 1,
        "rsrp_dbm"
    ] -= 40

    changed = engineer_features(modified)

    original_other_cells = original[
        original["cell_id"] != 1
    ].reset_index(drop=True)

    changed_other_cells = changed[
        changed["cell_id"] != 1
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_other_cells,
        changed_other_cells
    )


def test_current_sample_excluded_from_history(dataset):
    cell = dataset[
        dataset["cell_id"] == 1
    ].sort_values("timestamp").reset_index(drop=True)

    timestamp = cell.loc[10, "timestamp"]

    original = engineer_features(cell)

    modified = cell.copy(deep=True)

    modified.loc[10, "rsrp_dbm"] -= 50

    changed = engineer_features(modified)

    original_row = original[
        original["timestamp"] == timestamp
    ].iloc[0]

    changed_row = changed[
        changed["timestamp"] == timestamp
    ].iloc[0]

    for feature in [
        "rsrp_dbm_rolling_mean",
        "rsrp_dbm_rolling_std"
    ]:
        assert np.isclose(
            original_row[feature],
            changed_row[feature]
        )


def test_labels_do_not_affect_features(dataset):
    original = engineer_features(dataset)

    modified = dataset.copy(deep=True)

    modified["is_anomaly"] = 0
    modified["anomaly_type"] = "normal"

    changed = engineer_features(modified)

    label_columns = [
        "is_anomaly",
        "anomaly_type"
    ]

    pd.testing.assert_frame_equal(
        original.drop(columns=label_columns),
        changed.drop(columns=label_columns)
    )


def test_chronological_split(dataset):
    df = engineer_features(dataset)

    timestamps = np.sort(
        df["timestamp"].unique()
    )

    train_end = timestamps[
        int(len(timestamps) * 0.50)
    ]

    val_end = timestamps[
        int(len(timestamps) * 0.70)
    ]

    gap = pd.Timedelta(seconds=10)

    train = df[
        df["timestamp"] < train_end
    ]

    validation = df[
        (df["timestamp"] >= train_end + gap)
        & (df["timestamp"] < val_end)
    ]

    test = df[
        df["timestamp"] >= val_end + gap
    ]

    assert len(train) == 9900
    assert len(validation) == 3760
    assert len(test) == 5740

    assert (
        train["timestamp"].max()
        < validation["timestamp"].min()
    )

    assert (
        validation["timestamp"].max()
        < test["timestamp"].min()
    )

    assert (
        validation["timestamp"].min()
        - train["timestamp"].max()
        > gap
    )

    assert (
        test["timestamp"].min()
        - validation["timestamp"].max()
        > gap
    )

    assert set(train.index).isdisjoint(
        validation.index
    )

    assert set(train.index).isdisjoint(
        test.index
    )

    assert set(validation.index).isdisjoint(
        test.index
    )


def test_input_order_independence(dataset):
    original = engineer_features(dataset)

    shuffled = dataset.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    changed = engineer_features(shuffled)

    pd.testing.assert_frame_equal(
        original,
        changed
    )
