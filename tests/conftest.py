"""Shared fixtures for the SME credit-risk scorer tests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scorer.data import generate_dataset, load_data  # noqa: E402

from tests.profiles import RISKY_PROFILE, SAFE_PROFILE  # noqa: F401


@pytest.fixture(scope="session")
def df():
    return load_data()


@pytest.fixture(scope="session")
def generated_df():
    return generate_dataset(n=2000, seed=42)
