"""Train the ANN and baselines, evaluate, and save charts and metrics.

Run from the project root:

    python train.py

Outputs:
    assets/metrics.json            train and test metrics for every model
    assets/confusion-matrix.png    ANN confusion matrix on the test split
    assets/roc-curve.png           ROC curves for all models (test split)
    assets/model-comparison.png    test accuracy, F1 and ROC AUC by model
    assets/loss-curve.png          ANN training loss per epoch
    models/ann-model.joblib        fitted ANN pipeline (scaler + MLP)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data import CLASS_NAMES, class_counts, load_dataset, split_dataset
from src.evaluate import compute_metrics, roc_points
from src.model import build_ann, build_models

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
ANN_NAME = "ANN (MLP 32-16)"


def save_confusion_matrix(matrix, path: Path) -> None:
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, shrink=0.85)
    ax.set_xticks([0, 1], labels=[f"predicted {name}" for name in CLASS_NAMES])
    ax.set_yticks([0, 1], labels=[f"actual {name}" for name in CLASS_NAMES])
    for row in range(2):
        for col in range(2):
            color = "white" if matrix[row, col] > matrix.max() / 2 else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    fontsize=16, color=color)
    ax.set_title("ANN confusion matrix (test split)", fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_roc_curves(models, X_test, y_test, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, model in models.items():
        fpr, tpr, auc = roc_points(model, X_test, y_test)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curves on the test split (benign as positive class)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_model_comparison(results, path: Path) -> None:
    names = list(results)
    metrics = ["accuracy", "f1", "roc_auc"]
    labels = ["accuracy", "F1 score", "ROC AUC"]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for offset, (metric, label) in enumerate(zip(metrics, labels)):
        values = [results[name]["test"][metric] for name in names]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, labels=names, rotation=12, ha="right")
    ax.set_ylim(0.85, 1.03)
    ax.set_ylabel("test score")
    ax.set_title("Model comparison on the held out test split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_loss_curve(ann, path: Path) -> None:
    loss = ann.named_steps["mlp"].loss_curve_
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(range(1, len(loss) + 1), loss, linewidth=2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_title("ANN training loss (early stopping on validation split)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    X, y, feature_names = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    print(f"dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"class counts: {class_counts(y)}")
    print(f"train: {len(y_train)} samples, test: {len(y_test)} samples")

    models = build_models()
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = {
            "train": compute_metrics(model, X_train, y_train),
            "test": compute_metrics(model, X_test, y_test),
        }
        test = results[name]["test"]
        print(
            f"{name:26s} test accuracy {test['accuracy']:.4f} "
            f"F1 {test['f1']:.4f} ROC AUC {test['roc_auc']:.4f}"
        )

    ann = models[ANN_NAME]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(build_ann(), X_train, y_train, cv=cv)
    print(
        f"ANN 5-fold cross validation accuracy on train split: "
        f"{cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
    )
    payload = {
        "dataset": (
            "Wisconsin Diagnostic Breast Cancer, loaded with scikit-learn "
            "load_breast_cancer (UCI Machine Learning Repository)"
        ),
        "samples": int(X.shape[0]),
        "features": feature_names,
        "class_counts": class_counts(y),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "split": "stratified 80/20, random state 42",
        "ann_epochs_trained": int(ann.named_steps["mlp"].n_iter_),
        "ann_cross_validation_accuracy_mean": float(cv_scores.mean()),
        "ann_cross_validation_accuracy_std": float(cv_scores.std()),
        "models": results,
    }
    (ASSETS / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    joblib.dump(ann, MODELS / "ann-model.joblib")

    save_confusion_matrix(
        results[ANN_NAME]["test"]["confusion_matrix"],
        ASSETS / "confusion-matrix.png",
    )
    save_roc_curves(models, X_test, y_test, ASSETS / "roc-curve.png")
    save_model_comparison(results, ASSETS / "model-comparison.png")
    save_loss_curve(ann, ASSETS / "loss-curve.png")
    print("saved assets/metrics.json, 4 charts and models/ann-model.joblib")


if __name__ == "__main__":
    main()
