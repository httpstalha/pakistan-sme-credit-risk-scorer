"""Tests for the FastAPI service."""

from fastapi.testclient import TestClient

from api import app
from tests.profiles import RISKY_PROFILE, SAFE_PROFILE

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "LogisticRegression"
    assert body["training_rows"] == 2000
    assert "features" in body
    assert "default_rate" in body


def test_score_valid_payload():
    response = client.post("/score", json=SAFE_PROFILE)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "default_probability",
        "risk_band",
        "decision",
        "top_factors",
    }
    assert body["risk_band"] == "Low"
    assert body["decision"] == "Approve"
    assert len(body["top_factors"]) == 3


def test_score_risky_payload():
    response = client.post("/score", json=RISKY_PROFILE)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_band"] == "High"
    assert body["decision"] == "Reject"


def test_score_invalid_revenue_returns_422():
    payload = dict(SAFE_PROFILE, monthly_revenue_pkr=100)
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_score_invalid_utility_pct_returns_422():
    payload = dict(SAFE_PROFILE, utility_bills_on_time_pct=150)
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_score_unknown_sector_returns_422():
    payload = dict(SAFE_PROFILE, sector="crypto")
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_score_missing_field_returns_422():
    payload = dict(SAFE_PROFILE)
    del payload["sector"]
    response = client.post("/score", json=payload)
    assert response.status_code == 422
