import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_dataset import generate_dataset


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n_samples=20000, seed=42)


def test_dataset_size(dataset):
    assert len(dataset) == 20000


def test_required_columns(dataset):
    required_columns = {
        "timestamp",
        "network_type",
        "cell_id",
        "bandwidth_mhz",
        "network_load",
        "rsrp_dbm",
        "rsrq_db",
        "sinr_db",
        "dl_throughput_mbps",
        "latency_ms",
        "anomaly_type",
        "is_anomaly"
    }

    assert required_columns.issubset(dataset.columns)


def test_no_missing_values(dataset):
    assert not dataset.isna().any().any()


def test_network_configuration(dataset):
    assert dataset["cell_id"].nunique() == 20

    lte = dataset[dataset["network_type"] == "LTE"]
    nr = dataset[dataset["network_type"] == "5G NR"]

    assert len(lte) == 10000
    assert len(nr) == 10000

    assert lte["cell_id"].nunique() == 10
    assert nr["cell_id"].nunique() == 10

    assert (lte["bandwidth_mhz"] == 20).all()
    assert (nr["bandwidth_mhz"] == 100).all()


def test_kpi_ranges(dataset):
    assert dataset["rsrp_dbm"].between(-145, -65).all()
    assert dataset["rsrq_db"].between(-25, -3).all()
    assert dataset["sinr_db"].between(-20, 35).all()
    assert dataset["network_load"].between(0, 1).all()
    assert dataset["latency_ms"].between(5, 250).all()
    assert (dataset["dl_throughput_mbps"] >= 0).all()


def test_anomaly_labels(dataset):
    expected_labels = {
        "normal",
        "congestion",
        "interference",
        "coverage_loss"
    }

    assert set(dataset["anomaly_type"].unique()) == expected_labels

    expected_binary = (
        dataset["anomaly_type"] != "normal"
    ).astype(int)

    assert (dataset["is_anomaly"] == expected_binary).all()


def test_temporal_consistency(dataset):
    assert not dataset.duplicated(
        subset=["cell_id", "timestamp"]
    ).any()

    for _, cell in dataset.groupby("cell_id"):
        timestamps = pd.to_datetime(
            cell["timestamp"]
        ).sort_values()

        differences = timestamps.diff().dropna()

        assert (
            differences == pd.Timedelta(seconds=1)
        ).all()


def test_reproducibility(dataset):
    regenerated = generate_dataset(
        n_samples=20000,
        seed=42
    )

    pd.testing.assert_frame_equal(
        dataset,
        regenerated
    )