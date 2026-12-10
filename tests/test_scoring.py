"""Tests for single-application scoring."""

from tests.profiles import RISKY_PROFILE, SAFE_PROFILE

from scorer.scoring import decision_for_band, risk_band, score_application


def test_safe_profile_scores_lower_than_risky_profile():
    safe = score_application(SAFE_PROFILE)
    risky = score_application(RISKY_PROFILE)
    assert safe["default_probability"] < risky["default_probability"]


def test_safe_profile_is_low_approve():
    result = score_application(SAFE_PROFILE)
    assert result["risk_band"] == "Low"
    assert result["decision"] == "Approve"


def test_risky_profile_is_high_reject():
    result = score_application(RISKY_PROFILE)
    assert result["risk_band"] == "High"
    assert result["decision"] == "Reject"


def test_probability_in_unit_interval():
    for profile in (SAFE_PROFILE, RISKY_PROFILE):
        result = score_application(profile)
        assert 0.0 <= result["default_probability"] <= 1.0


def test_band_boundaries():
    assert risk_band(0.0) == "Low"
    assert risk_band(0.2499) == "Low"
    assert risk_band(0.25) == "Medium"
    assert risk_band(0.50) == "Medium"
    assert risk_band(0.5001) == "High"
    assert risk_band(1.0) == "High"


def test_decision_mapping():
    assert decision_for_band("Low") == "Approve"
    assert decision_for_band("Medium") == "Review"
    assert decision_for_band("High") == "Reject"


def test_top_factors_returns_exactly_three_strings():
    for profile in (SAFE_PROFILE, RISKY_PROFILE):
        factors = score_application(profile)["top_factors"]
        assert len(factors) == 3
        assert all(isinstance(f, str) and f for f in factors)


def test_risky_factors_name_real_risk_drivers():
    factors = score_application(RISKY_PROFILE)["top_factors"]
    joined = " ".join(factors)
    assert "Previous loan defaults" in joined
    assert "Utility bills" in joined
