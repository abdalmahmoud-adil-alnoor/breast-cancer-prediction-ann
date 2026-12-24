"""Inference with the trained ANN.

Examples, run from the project root after ``python train.py``:

    python predict.py
        Predict two real samples from the dataset, one malignant and
        one benign, as a smoke test.

    python predict.py --features "17.99,10.38,122.8,..."
        Predict one sample given its 30 comma separated feature values
        in the dataset feature order (see assets/metrics.json).

    python predict.py --csv samples.csv
        Predict every row of a CSV file with 30 numeric columns.
        A header row is detected and skipped automatically.

This is an educational model, not a medical device. Never use it for
diagnosis or treatment decisions.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from src.data import CLASS_NAMES, load_dataset

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ann-model.joblib"
N_FEATURES = 30


def load_model(path: Path = MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"model not found at {path}; run python train.py first"
        )
    return joblib.load(path)


def predict_samples(model, samples) -> list[dict]:
    """Predict label and class probabilities for a 2D array of samples."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.shape[1] != N_FEATURES:
        raise ValueError(
            f"expected {N_FEATURES} feature values per sample, "
            f"got {samples.shape[1]}"
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("feature values must all be finite numbers")
    probabilities = model.predict_proba(samples)
    results = []
    for row in probabilities:
        label = int(np.argmax(row))
        results.append(
            {
                "label": CLASS_NAMES[label],
                "probability_malignant": float(row[0]),
                "probability_benign": float(row[1]),
            }
        )
    return results


def parse_features(text: str) -> np.ndarray:
    values = [float(part) for part in text.replace(";", ",").split(",") if part.strip()]
    return np.asarray(values, dtype=float)


def read_csv_samples(path: Path) -> np.ndarray:
    rows = []
    with open(path, newline="") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            try:
                rows.append([float(value) for value in row])
            except ValueError:
                continue  # header row
    if not rows:
        raise ValueError(f"no numeric rows found in {path}")
    return np.asarray(rows, dtype=float)


def demo_samples():
    """One real malignant and one real benign sample from the dataset."""
    X, y, _ = load_dataset()
    malignant = X[y == 0][0]
    benign = X[y == 1][0]
    return np.vstack([malignant, benign]), ["malignant", "benign"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--features", help="30 comma separated feature values")
    group.add_argument("--csv", help="CSV file with 30 numeric columns")
    args = parser.parse_args()

    model = load_model()
    if args.features:
        samples, truth = parse_features(args.features), [None]
    elif args.csv:
        samples = read_csv_samples(Path(args.csv))
        truth = [None] * len(samples)
    else:
        samples, truth = demo_samples()

    for actual, result in zip(truth, predict_samples(model, samples)):
        line = (
            f"predicted {result['label']:9s} "
            f"P(malignant)={result['probability_malignant']:.3f} "
            f"P(benign)={result['probability_benign']:.3f}"
        )
        if actual:
            line += f"  (actual {actual})"
        print(line)


if __name__ == "__main__":
    main()
