"""Tests for the synthetic dataset generator and loader."""

import pandas as pd

from scorer.data import COLUMNS, SECTORS, generate_dataset


def test_generator_is_deterministic():
    first = generate_dataset(n=2000, seed=42)
    second = generate_dataset(n=2000, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_generator_row_count(generated_df):
    assert len(generated_df) == 2000


def test_all_expected_columns_present(generated_df):
    assert list(generated_df.columns) == COLUMNS


def test_no_missing_values(generated_df):
    assert int(generated_df.isna().sum().sum()) == 0


def test_default_rate_in_expected_range(generated_df):
    rate = generated_df["defaulted"].mean()
    assert 0.10 <= rate <= 0.30


def test_sectors_are_valid(generated_df):
    assert set(generated_df["sector"].unique()) <= set(SECTORS)


def test_value_ranges(generated_df):
    assert generated_df["business_age_years"].between(0, 30).all()
    assert generated_df["city_tier"].isin([1, 2, 3]).all()
    assert generated_df["monthly_revenue_pkr"].between(20_000, 5_000_000).all()
    assert generated_df["utility_bills_on_time_pct"].between(40, 100).all()
    assert generated_df["employees"].between(1, 120).all()
    assert generated_df["defaulted"].isin([0, 1]).all()
