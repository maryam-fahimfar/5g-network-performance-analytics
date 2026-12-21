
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
def raw_dataset():
    return generate_dataset(n_samples=20000, seed=42)


@pytest.fixture(scope="module")
def processed_dataset(raw_dataset):
    return engineer_features(raw_dataset, window=10)


def test_processed_dataset_size(processed_dataset):
    assert len(processed_dataset) == 19800


def test_feature_count(processed_dataset):
    assert len(processed_dataset.columns) == 40


def test_no_missing_values(processed_dataset):
    assert not processed_dataset.isna().any().any()


def test_no_infinite_values(processed_dataset):
    numeric = processed_dataset.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(numeric.to_numpy()).all()


def test_physical_features_exist(processed_dataset):
    expected_features = {
        "spectral_efficiency",
        "theoretical_capacity",
        "capacity_utilization",
        "latency_excess"
    }

    assert expected_features.issubset(
        processed_dataset.columns
    )


def test_temporal_features_exist(processed_dataset):
    metrics = [
        "rsrp_dbm",
        "rsrq_db",
        "sinr_db",
        "network_load",
        "dl_throughput_mbps",
        "latency_ms"
    ]

    suffixes = [
        "_change",
        "_rolling_mean",
        "_rolling_std",
        "_deviation"
    ]

    for metric in metrics:
        for suffix in suffixes:
            assert metric + suffix in processed_dataset.columns


def test_spectral_efficiency(processed_dataset):
    expected = (
        processed_dataset["dl_throughput_mbps"]
        / processed_dataset["bandwidth_mhz"]
    )

    np.testing.assert_allclose(
        processed_dataset["spectral_efficiency"],
        expected
    )


def test_theoretical_capacity(processed_dataset):
    sinr_linear = (
        10 ** (processed_dataset["sinr_db"] / 10)
    )

    expected = (
        processed_dataset["bandwidth_mhz"]
        * np.log2(1 + sinr_linear)
    )

    np.testing.assert_allclose(
        processed_dataset["theoretical_capacity"],
        expected
    )


def test_capacity_utilization(processed_dataset):
    expected = (
        processed_dataset["dl_throughput_mbps"]
        / processed_dataset["theoretical_capacity"].clip(
            lower=0.001
        )
    )

    np.testing.assert_allclose(
        processed_dataset["capacity_utilization"],
        expected
    )


def test_latency_excess(processed_dataset):
    baseline = np.where(
        processed_dataset["network_type"] == "LTE",
        30,
        15
    )

    expected = (
        processed_dataset["latency_ms"] - baseline
    )

    np.testing.assert_allclose(
        processed_dataset["latency_excess"],
        expected
    )


def test_rolling_mean(raw_dataset, processed_dataset):
    for cell_id in raw_dataset["cell_id"].unique():

        raw_cell = raw_dataset[
            raw_dataset["cell_id"] == cell_id
        ].sort_values("timestamp")

        processed_cell = processed_dataset[
            processed_dataset["cell_id"] == cell_id
        ].sort_values("timestamp")

        expected = raw_cell["rsrp_dbm"].iloc[:10].mean()

        actual = processed_cell.iloc[0][
            "rsrp_dbm_rolling_mean"
        ]

        assert np.isclose(actual, expected)


def test_temporal_deviation(processed_dataset):
    expected = (
        processed_dataset["rsrp_dbm"]
        - processed_dataset["rsrp_dbm_rolling_mean"]
    )

    np.testing.assert_allclose(
        processed_dataset["rsrp_dbm_deviation"],
        expected
    )


def test_input_dataset_not_modified(raw_dataset):
    original = raw_dataset.copy(deep=True)

    engineer_features(raw_dataset)

    pd.testing.assert_frame_equal(
        raw_dataset,
        original
    )
