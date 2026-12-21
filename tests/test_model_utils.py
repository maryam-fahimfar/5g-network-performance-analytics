
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_dataset import generate_dataset
from feature_engineering import engineer_features

from model_utils import (
    get_static_features,
    get_temporal_features,
    chronological_split,
    scale_features,
    find_threshold
)


@pytest.fixture(scope="module")
def dataset():
    raw = generate_dataset(n_samples=20000, seed=42)
    return engineer_features(raw)


@pytest.fixture(scope="module")
def splits(dataset):
    return chronological_split(dataset)


def test_static_feature_count():
    features = get_static_features()

    assert len(features) == 10
    assert len(set(features)) == 10


def test_temporal_feature_count(dataset):
    features = get_temporal_features(dataset)

    assert len(features) == 34
    assert len(set(features)) == 34

    assert set(features).issubset(dataset.columns)


def test_static_feature_order(dataset):
    static = get_static_features()
    temporal = get_temporal_features(dataset)

    assert temporal[:10] == static


def test_no_target_leakage(dataset):
    features = get_temporal_features(dataset)

    forbidden = {
        "is_anomaly",
        "anomaly_type",
        "timestamp",
        "cell_id"
    }

    assert forbidden.isdisjoint(features)


def test_split_sizes(splits):
    train, val, test = splits

    assert len(train) == 9900
    assert len(val) == 3760
    assert len(test) == 5740


def test_split_chronology(splits):
    train, val, test = splits

    gap = pd.Timedelta(seconds=10)

    assert (
        val["timestamp"].min()
        - train["timestamp"].max()
        > gap
    )

    assert (
        test["timestamp"].min()
        - val["timestamp"].max()
        > gap
    )


def test_split_no_overlap(splits):
    train, val, test = splits

    assert set(train.index).isdisjoint(val.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(val.index).isdisjoint(test.index)


def test_scaled_feature_shapes(dataset, splits):
    train, val, test = splits

    features = get_temporal_features(dataset)

    X_train, X_val, X_test, scaler = scale_features(
        train, val, test, features
    )

    assert X_train.shape == (9900, 34)
    assert X_val.shape == (3760, 34)
    assert X_test.shape == (5740, 34)

    for X in (X_train, X_val, X_test):
        assert np.isfinite(X).all()


def test_scaler_training_only(dataset, splits):
    train, val, test = splits

    features = get_temporal_features(dataset)

    X_train, X_val, X_test, scaler = scale_features(
        train, val, test, features
    )

    np.testing.assert_allclose(
        scaler.mean_,
        train[features].mean().to_numpy(),
        atol=1e-10
    )

    np.testing.assert_allclose(
        X_train.mean(axis=0),
        np.zeros(len(features)),
        atol=1e-10
    )

    assert scaler.n_samples_seen_ == len(train)


def test_scaler_independent_of_test_data(dataset, splits):
    train, val, test = splits

    features = get_temporal_features(dataset)

    _, _, _, original_scaler = scale_features(
        train, val, test, features
    )

    modified_test = test.copy()
    modified_test[features] += 1000

    _, _, _, modified_scaler = scale_features(
        train, val, modified_test, features
    )

    np.testing.assert_allclose(
        original_scaler.mean_,
        modified_scaler.mean_
    )

    np.testing.assert_allclose(
        original_scaler.scale_,
        modified_scaler.scale_
    )


def test_threshold_range():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    threshold = find_threshold(y_true, scores)

    assert scores.min() <= threshold <= scores.max()


def test_threshold_optimization():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    threshold = find_threshold(y_true, scores)

    predictions = (scores >= threshold).astype(int)

    assert f1_score(y_true, predictions) == 1.0
