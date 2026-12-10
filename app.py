"""Streamlit dashboard for the SME credit-risk scorer.

Fill in a business profile, get a default probability, risk band, lending
decision and the three factors driving the score — plus the dataset and
model stats behind it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from scorer.data import load_data
from scorer.model import model_info
from scorer.scoring import score_application

st.set_page_config(page_title="SME Credit Risk Scorer", page_icon="🏦")
st.title("🏦 Pakistan SME Credit Risk Scorer")
st.write(
    "Pakistan has around 5.2 million SMEs contributing roughly 40% of GDP, "
    "yet most cannot get a bank loan because banks have no data-driven way "
    "to score informal businesses. Enter a business profile below and get "
    "a default probability, a risk band, a lending decision and the reasons "
    "behind the score."
)

SECTORS = ["retail", "manufacturing", "services", "agriculture", "wholesale", "food"]

with st.form("sme_profile"):
    col1, col2 = st.columns(2)
    with col1:
        business_age = st.number_input("Business age (years)", 0, 50, 8)
        sector = st.selectbox("Sector", SECTORS, index=0)
        city_tier = st.selectbox(
            "City tier",
            [1, 2, 3],
            format_func=lambda t: {
                1: "1 — Karachi / Lahore / Islamabad",
                2: "2 — Other large cities",
                3: "3 — Smaller towns",
            }[t],
        )
        revenue = st.number_input("Monthly revenue (PKR)", 10_000, 100_000_000, 800_000, step=10_000)
        profit = st.number_input("Monthly profit (PKR)", 0, 100_000_000, 120_000, step=5_000)
        employees = st.number_input("Employees", 1, 1000, 12)
        owner_education = st.number_input("Owner education (years)", 0, 25, 14)
    with col2:
        years_with_bank = st.number_input("Years with bank", 0, 50, 5)
        has_bank_account = st.checkbox("Has a bank account", value=True)
        utility_on_time = st.slider("Utility bills paid on time (%)", 0, 100, 95)
        previous_loans = st.number_input("Previous loans", 0, 20, 1)
        previous_defaults = st.number_input("Previous loan defaults", 0, 10, 0)
        has_collateral = st.checkbox("Has collateral", value=True)
        is_registered = st.checkbox("Registered with NTN", value=True)

    submitted = st.form_submit_button("Score this business")

if submitted:
    profile = {
        "business_age_years": business_age,
        "sector": sector,
        "city_tier": city_tier,
        "monthly_revenue_pkr": revenue,
        "monthly_profit_pkr": profit,
        "employees": employees,
        "years_with_bank": years_with_bank,
        "has_bank_account": has_bank_account,
        "utility_bills_on_time_pct": utility_on_time,
        "previous_loans": previous_loans,
        "previous_defaults": previous_defaults,
        "has_collateral": has_collateral,
        "owner_education_years": owner_education,
        "is_registered_ntn": is_registered,
    }
    result = score_application(profile)
    prob = result["default_probability"]
    st.metric("Default probability", f"{prob:.1%}")
    band = result["risk_band"]
    if band == "Low":
        st.success(f"Risk band: {band} — Decision: {result['decision']}")
    elif band == "Medium":
        st.warning(f"Risk band: {band} — Decision: {result['decision']}")
    else:
        st.error(f"Risk band: {band} — Decision: {result['decision']}")
    st.subheader("Why this score")
    for factor in result["top_factors"]:
        st.write(f"- {factor}")

st.subheader("Dataset & model")
info = model_info()
df = load_data()
col1, col2, col3 = st.columns(3)
col1.metric("Training businesses", f"{info['training_rows']:,}")
col2.metric("Default rate", f"{info['default_rate']:.1%}")
col3.metric("Model", info["model_type"])
st.caption(
    "Trained on a synthetic dataset (seed 42) — no real customer data. "
    "This tool is a demonstration, not a licensed credit bureau or lending advice."
)
