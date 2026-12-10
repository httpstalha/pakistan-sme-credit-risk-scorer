"""FastAPI service for the SME credit-risk scorer.

Endpoints:
* ``GET /health`` — liveness check.
* ``GET /model-info`` — model type, features, training rows, default rate.
* ``POST /score`` — score one SME application; returns the default
  probability, risk band, decision and the top factors behind the score.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from pydantic import BaseModel, Field

from scorer.model import model_info
from scorer.scoring import score_application

app = FastAPI(
    title="Pakistan SME Credit Risk Scorer",
    description=(
        "Data-driven credit-risk scoring for Pakistani small businesses: "
        "default probability, risk band, lending decision and the reasons "
        "behind the score. Trained on a synthetic dataset — not a licensed "
        "credit bureau and not lending advice."
    ),
    version="0.1.0",
)


class SMEApplication(BaseModel):
    business_age_years: int = Field(ge=0, le=50)
    sector: Literal[
        "retail", "manufacturing", "services", "agriculture", "wholesale", "food"
    ]
    city_tier: int = Field(ge=1, le=3, description="1 = Karachi/Lahore/Islamabad, 2 = other large cities, 3 = smaller towns")
    monthly_revenue_pkr: float = Field(ge=10_000, le=100_000_000)
    monthly_profit_pkr: float = Field(ge=0, le=100_000_000)
    employees: int = Field(ge=1, le=1000)
    years_with_bank: int = Field(ge=0, le=50)
    has_bank_account: bool = False
    utility_bills_on_time_pct: float = Field(ge=0, le=100)
    previous_loans: int = Field(ge=0, le=20)
    previous_defaults: int = Field(ge=0, le=10)
    has_collateral: bool = False
    owner_education_years: int = Field(ge=0, le=25)
    is_registered_ntn: bool = False


class ScoreResponse(BaseModel):
    default_probability: float
    risk_band: Literal["Low", "Medium", "High"]
    decision: Literal["Approve", "Review", "Reject"]
    top_factors: list[str]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "pakistan-sme-credit-risk-scorer"}


@app.get("/model-info")
def get_model_info() -> dict:
    return model_info()


@app.post("/score", response_model=ScoreResponse)
def score(application: SMEApplication) -> dict:
    return score_application(application.model_dump())


__all__ = ["SMEApplication", "ScoreResponse", "app"]
