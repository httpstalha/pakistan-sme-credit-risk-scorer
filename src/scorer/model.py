"""Model training for the SME credit scorer.

The production model is a logistic regression on scaled numeric features
plus one-hot sector / city-tier features — chosen deliberately because a
lending decision has to be explainable: the coefficients tell you *why* a
business was scored risky. A random forest is trained alongside it in the
evaluation so the trade-off between interpretability and accuracy is
visible. No model file is stored in the repo: the model is trained on the
fly from the bundled CSV on first use (2,000 rows — under a second) and
cached in memory.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from scorer.data import load_data
from scorer.features import build_features, make_preprocessor

_MODEL: Pipeline | None = None


def train_model(df: pd.DataFrame) -> Pipeline:
    """Train the logistic-regression scoring pipeline on ``df``."""
    X, y = build_features(df)
    model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


def train_random_forest(df: pd.DataFrame) -> Pipeline:
    """Train a random-forest pipeline on ``df`` (comparison model)."""
    X, y = build_features(df)
    model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    model.fit(X, y)
    return model


def get_model() -> Pipeline:
    """Return the cached logistic model, training it on first use."""
    global _MODEL
    if _MODEL is None:
        _MODEL = train_model(load_data())
    return _MODEL


def model_info() -> dict:
    """Describe the production model and its training data."""
    from scorer.features import FEATURE_COLUMNS

    df = load_data()
    return {
        "model_type": "LogisticRegression",
        "features": FEATURE_COLUMNS,
        "training_rows": int(len(df)),
        "default_rate": round(float(df["defaulted"].mean()), 4),
        "target": "defaulted",
    }


__all__ = ["get_model", "model_info", "train_model", "train_random_forest"]
