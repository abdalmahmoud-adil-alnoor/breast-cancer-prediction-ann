"""Tests for data loading, the ANN, metrics and inference helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import parse_features, predict_samples  # noqa: E402
from src.data import class_counts, load_dataset, split_dataset  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.model import build_ann, build_models  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


@pytest.fixture(scope="module")
def split(dataset):
    X, y, _ = dataset
    return split_dataset(X, y)


@pytest.fixture(scope="module")
def trained_ann(split):
    X_train, _, y_train, _ = split
    model = build_ann()
    model.fit(X_train, y_train)
    return model


def test_dataset_shape_and_classes(dataset):
    X, y, feature_names = dataset
    assert X.shape == (569, 30)
    assert len(feature_names) == 30
    assert class_counts(y) == {"malignant": 212, "benign": 357}
    assert np.all(np.isfinite(X))


def test_split_is_stratified_and_complete(split):
    X_train, X_test, y_train, y_test = split
    assert len(y_train) == 455
    assert len(y_test) == 114
    # Stratification keeps the benign share close in both splits.
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_ann_learns_better_than_chance(trained_ann, split):
    _, X_test, _, y_test = split
    metrics = compute_metrics(trained_ann, X_test, y_test)
    assert metrics["accuracy"] > 0.90
    assert metrics["roc_auc"] > 0.95
    matrix = np.asarray(metrics["confusion_matrix"])
    assert matrix.shape == (2, 2)
    assert matrix.sum() == len(y_test)


def test_all_models_are_defined():
    models = build_models()
    assert set(models) == {
        "ANN (MLP 32-16)",
        "Logistic Regression",
        "Random Forest",
        "Support Vector Machine",
    }


def test_predict_samples_returns_probabilities(trained_ann, dataset):
    X, _, _ = dataset
    results = predict_samples(trained_ann, X[:3])
    assert len(results) == 3
    for result in results:
        assert result["label"] in {"malignant", "benign"}
        total = result["probability_malignant"] + result["probability_benign"]
        assert total == pytest.approx(1.0)


def test_predict_samples_rejects_wrong_feature_count(trained_ann):
    with pytest.raises(ValueError):
        predict_samples(trained_ann, np.zeros((1, 12)))


def test_parse_features():
    values = parse_features("1.5, 2.5,3.5")
    assert values.tolist() == [1.5, 2.5, 3.5]
