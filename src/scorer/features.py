"""Feature engineering for the SME credit scorer.

Builds the model-ready feature matrix from the raw SME profiles: numeric
features are scaled, categorical features (sector, city tier) are
one-hot encoded, and booleans are cast to 0/1.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "business_age_years",
    "monthly_revenue_pkr",
    "monthly_profit_pkr",
    "employees",
    "years_with_bank",
    "utility_bills_on_time_pct",
    "previous_loans",
    "previous_defaults",
    "owner_education_years",
]

BOOLEAN_FEATURES = [
    "has_bank_account",
    "has_collateral",
    "is_registered_ntn",
]

CATEGORICAL_FEATURES = ["sector", "city_tier"]

FEATURE_COLUMNS = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "defaulted"


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)``: raw feature frame and the default target.

    Booleans are cast to integers so the scaler treats them as numeric.
    The returned ``X`` keeps the original column names — the sklearn
    ``ColumnTransformer`` built by :func:`make_preprocessor` does the
    scaling and one-hot encoding inside the model pipeline.
    """
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    X = df[FEATURE_COLUMNS].copy()
    for col in BOOLEAN_FEATURES:
        X[col] = X[col].astype(int)
    X["city_tier"] = X["city_tier"].astype(str)
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def make_preprocessor() -> ColumnTransformer:
    """Preprocessor: scale numerics, one-hot encode categoricals."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES + BOOLEAN_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


__all__ = [
    "BOOLEAN_FEATURES",
    "CATEGORICAL_FEATURES",
    "FEATURE_COLUMNS",
    "NUMERIC_FEATURES",
    "TARGET_COLUMN",
    "build_features",
    "make_preprocessor",
]
