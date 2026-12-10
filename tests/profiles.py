"""Shared example profiles for the tests."""

SAFE_PROFILE = {
    "business_age_years": 15,
    "sector": "manufacturing",
    "city_tier": 1,
    "monthly_revenue_pkr": 2_000_000,
    "monthly_profit_pkr": 500_000,
    "employees": 40,
    "years_with_bank": 12,
    "has_bank_account": True,
    "utility_bills_on_time_pct": 98,
    "previous_loans": 1,
    "previous_defaults": 0,
    "has_collateral": True,
    "owner_education_years": 16,
    "is_registered_ntn": True,
}

RISKY_PROFILE = {
    "business_age_years": 1,
    "sector": "agriculture",
    "city_tier": 3,
    "monthly_revenue_pkr": 30_000,
    "monthly_profit_pkr": 2_000,
    "employees": 2,
    "years_with_bank": 0,
    "has_bank_account": False,
    "utility_bills_on_time_pct": 45,
    "previous_loans": 3,
    "previous_defaults": 2,
    "has_collateral": False,
    "owner_education_years": 6,
    "is_registered_ntn": False,
}
