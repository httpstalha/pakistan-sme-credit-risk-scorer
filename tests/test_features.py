"""Tests for feature engineering."""

import numpy as np

from scorer.features import (
    FEATURE_COLUMNS,
    build_features,
    make_preprocessor,
)


def test_build_features_row_counts_match(generated_df):
    X, y = build_features(generated_df)
    assert len(X) == len(y) == len(generated_df)
    assert list(X.columns) == FEATURE_COLUMNS


def test_build_features_target_is_binary(generated_df):
    _, y = build_features(generated_df)
    assert set(y.unique()) <= {0, 1}


def test_no_nans_after_transform(generated_df):
    X, y = build_features(generated_df)
    transformed = make_preprocessor().fit_transform(X, y)
    assert not np.isnan(transformed).any()


def test_one_hot_covers_sectors_and_city_tiers(generated_df):
    X, y = build_features(generated_df)
    preprocessor = make_preprocessor().fit(X, y)
    names = preprocessor.get_feature_names_out()
    assert any(n.startswith("cat__sector_") for n in names)
    assert any(n.startswith("cat__city_tier_") for n in names)


def test_missing_column_raises(generated_df):
    bad = generated_df.drop(columns=["sector"])
    try:
        build_features(bad)
    except ValueError as exc:
        assert "sector" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing column")
