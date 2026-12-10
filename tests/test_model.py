"""Tests for model training."""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from scorer.features import build_features
from scorer.model import get_model, model_info, train_model, train_random_forest


def test_train_model_returns_fitted_pipeline(generated_df):
    model = train_model(generated_df)
    assert hasattr(model, "predict_proba")
    X, _ = build_features(generated_df)
    proba = model.predict_proba(X)
    assert proba.shape == (len(generated_df), 2)


def test_predict_proba_in_unit_interval(generated_df):
    model = train_model(generated_df)
    X, _ = build_features(generated_df)
    proba = model.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_holdout_roc_auc_above_threshold(generated_df):
    train_df, test_df = train_test_split(
        generated_df, test_size=0.2, random_state=42, stratify=generated_df["defaulted"]
    )
    model = train_model(train_df)
    X_test, y_test = build_features(test_df)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    assert auc >= 0.70


def test_random_forest_trains_and_predicts(generated_df):
    model = train_random_forest(generated_df)
    X, _ = build_features(generated_df)
    proba = model.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert not np.isnan(proba).any()


def test_get_model_is_cached(df):
    first = get_model()
    second = get_model()
    assert first is second


def test_model_info_keys(df):
    info = model_info()
    assert info["model_type"] == "LogisticRegression"
    assert info["training_rows"] == 2000
    assert 0.10 <= info["default_rate"] <= 0.30
    assert "business_age_years" in info["features"]
