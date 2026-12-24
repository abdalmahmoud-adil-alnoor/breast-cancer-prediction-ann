"""Model definitions: the ANN plus three classical baselines.

The ANN is a scikit-learn MLPClassifier (a feed-forward artificial
neural network) with two hidden layers of 32 and 16 units, ReLU
activations, the Adam solver and early stopping on an internal
validation split. That configuration was selected by 5-fold cross
validation on the training split only, never on the test split.

Every model that is sensitive to feature scale is wrapped in a pipeline
that standardizes features using training-split statistics only.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42


def build_ann() -> Pipeline:
    """Return the ANN (MLP) pipeline used for the shipped model."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=0.01,
                    learning_rate_init=0.005,
                    max_iter=1000,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_models() -> dict:
    """Return {display name: estimator} for the ANN and the baselines."""
    return {
        "ANN (MLP 32-16)": build_ann(),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", random_state=RANDOM_STATE)),
            ]
        ),
    }
