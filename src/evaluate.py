"""Metric computation shared by training, inference and tests."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def positive_scores(model, X) -> np.ndarray:
    """Return a continuous score for the benign class (label 1).

    Uses predicted probabilities when available and falls back to the
    decision function (for example for the SVM baseline).
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(model, X, y) -> dict:
    """Return classification metrics for one fitted model on one split."""
    predicted = model.predict(X)
    scores = positive_scores(model, X)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def roc_points(model, X, y):
    """Return (false positive rate, true positive rate, auc) for plotting."""
    scores = positive_scores(model, X)
    fpr, tpr, _ = roc_curve(y, scores)
    return fpr, tpr, float(roc_auc_score(y, scores))
