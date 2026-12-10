"""Synthetic SME credit dataset generator.

Pakistan has roughly 5.2 million small and medium enterprises contributing
about 40% of GDP, yet most cannot get a bank loan: banks have no
data-driven way to score informal businesses. This generator builds a
deterministic synthetic dataset of Pakistani SME profiles with a plausible
default outcome, so the scorer can be trained and evaluated without any
real customer data.

The default outcome comes from a logistic risk function of the profile:
young businesses, low revenue, late utility bills, previous defaults, no
collateral and no NTN registration raise the risk of default. The
intercept is calibrated so the overall default rate lands near 20%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["retail", "manufacturing", "services", "agriculture", "wholesale", "food"]

# Sector risk offsets in the logistic risk function (agriculture is the
# riskiest — seasonal cash flows; manufacturing the safest).
SECTOR_RISK = {
    "retail": 0.10,
    "manufacturing": -0.15,
    "services": 0.00,
    "agriculture": 0.45,
    "wholesale": -0.05,
    "food": 0.20,
}

COLUMNS = [
    "business_age_years",
    "sector",
    "city_tier",
    "monthly_revenue_pkr",
    "monthly_profit_pkr",
    "employees",
    "years_with_bank",
    "has_bank_account",
    "utility_bills_on_time_pct",
    "previous_loans",
    "previous_defaults",
    "has_collateral",
    "owner_education_years",
    "is_registered_ntn",
    "defaulted",
]

# Intercept calibrated (with the coefficients below) for a ~20% default rate.
INTERCEPT = -1.35


def generate_dataset(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic SME profiles with a ``defaulted`` target."""
    rng = np.random.default_rng(seed)

    business_age = rng.integers(0, 31, size=n)
    sector = rng.choice(SECTORS, size=n)
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.35, 0.40, 0.25])

    # Lognormal revenue: median ~PKR 400k, long right tail up to ~5M.
    revenue = np.clip(
        rng.lognormal(mean=np.log(400_000), sigma=0.9, size=n), 20_000, 5_000_000
    ).round(-3)
    margin = rng.uniform(0.05, 0.35, size=n)
    profit = np.maximum((revenue * margin).round(-2), 1_000)

    employees = np.clip(rng.poisson(9, size=n) + 1, 1, 120)
    years_with_bank = np.clip(
        (business_age * rng.uniform(0.0, 0.9, size=n)).astype(int), 0, 20
    )
    has_bank_account = rng.random(n) < 0.88
    utility_on_time = np.clip(
        rng.normal(82, 14, size=n), 40, 100
    ).round(1)
    previous_loans = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.35, 0.30, 0.18, 0.10, 0.05, 0.02])
    previous_defaults = np.minimum(
        rng.choice([0, 0, 0, 1, 1, 2, 3], size=n), previous_loans
    )
    has_collateral = rng.random(n) < 0.45
    owner_education = rng.integers(0, 19, size=n)
    is_registered = rng.random(n) < 0.55

    log_revenue = np.log(revenue / 100_000.0)
    logit = (
        INTERCEPT
        - 0.045 * business_age
        - 0.45 * log_revenue
        - 0.045 * (utility_on_time - 70.0)
        + 0.95 * previous_defaults
        + 0.22 * previous_loans
        + 0.70 * (~has_collateral)
        + 0.60 * (~is_registered)
        - 0.035 * owner_education
        - 0.03 * years_with_bank
        - 0.015 * employees
        + 0.35 * (city_tier == 3)
        + 0.10 * (city_tier == 2)
        + np.array([SECTOR_RISK[s] for s in sector])
        - 0.02 * (margin * 100.0 - 20.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    defaulted = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "business_age_years": business_age,
            "sector": sector,
            "city_tier": city_tier,
            "monthly_revenue_pkr": revenue.astype(int),
            "monthly_profit_pkr": profit.astype(int),
            "employees": employees,
            "years_with_bank": years_with_bank,
            "has_bank_account": has_bank_account,
            "utility_bills_on_time_pct": utility_on_time,
            "previous_loans": previous_loans,
            "previous_defaults": previous_defaults,
            "has_collateral": has_collateral,
            "owner_education_years": owner_education,
            "is_registered_ntn": is_registered,
            "defaulted": defaulted,
        }
    )[COLUMNS]


def load_data(path: str | None = None) -> pd.DataFrame:
    """Load the bundled CSV (``data/sme_credit_sample.csv`` by default)."""
    from pathlib import Path

    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "data" / "sme_credit_sample.csv"
    return pd.read_csv(path)


__all__ = ["COLUMNS", "SECTORS", "generate_dataset", "load_data"]
