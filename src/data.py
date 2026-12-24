"""Data loading for the Wisconsin Diagnostic Breast Cancer dataset.

The data ships with scikit-learn as ``load_breast_cancer``. It is a real
public dataset (UCI Machine Learning Repository, collected at the
University of Wisconsin Hospitals, Madison) built from digitized images
of fine needle aspirates of breast masses: 569 samples, 30 numeric
features, and a binary target where 0 means malignant and 1 means benign.
No synthetic data is generated anywhere in this project.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASS_NAMES = ["malignant", "benign"]


def load_dataset():
    """Return (X, y, feature_names) for the full dataset."""
    bunch = load_breast_cancer()
    return bunch.data, bunch.target, list(bunch.feature_names)


def split_dataset(X, y):
    """Stratified 80/20 train/test split with a fixed seed.

    Stratification keeps the malignant/benign ratio the same in both
    splits. Scaling is deliberately not done here: each model pipeline
    fits its own scaler on the training split only, so no information
    from the test split leaks into training.
    """
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def class_counts(y) -> dict:
    """Return {class_name: count} for a label array."""
    values, counts = np.unique(y, return_counts=True)
    return {CLASS_NAMES[int(v)]: int(c) for v, c in zip(values, counts)}
