"""Score a single SME loan application.

Turns a business profile into a default probability, a risk band, an
approve / review / reject decision, and the three factors that most drive
the score — derived from the logistic regression's coefficients, so the
reasoning is transparent instead of a black box.
"""

from __future__ import annotations

import pandas as pd

from scorer.features import FEATURE_COLUMNS
from scorer.model import get_model

# Band edges on the predicted default probability.
LOW_MAX = 0.25
MEDIUM_MAX = 0.50

BAND_DECISION = {"Low": "Approve", "Medium": "Review", "High": "Reject"}

# Human-readable labels for the model's input features. One-hot features
# arrive as e.g. ``cat__sector_agriculture`` / ``cat__city_tier_3``.
_NUMERIC_LABELS = {
    "business_age_years": ("Business age", "years"),
    "monthly_revenue_pkr": ("Monthly revenue", "PKR"),
    "monthly_profit_pkr": ("Monthly profit", "PKR"),
    "employees": ("Employees", ""),
    "years_with_bank": ("Years with bank", "years"),
    "utility_bills_on_time_pct": ("Utility bills paid on time", "%"),
    "previous_loans": ("Previous loans", ""),
    "previous_defaults": ("Previous loan defaults", ""),
    "owner_education_years": ("Owner education", "years"),
    "has_bank_account": ("Bank account", ""),
    "has_collateral": ("Collateral", ""),
    "is_registered_ntn": ("NTN registration", ""),
}


def _format_value(raw_name: str, value) -> str:
    """Render one transformed feature as a plain-English phrase."""
    if raw_name.startswith("cat__sector_"):
        return f"Sector: {raw_name[len('cat__sector_'):]}"
    if raw_name.startswith("cat__city_tier_"):
        return f"City tier {raw_name[len('cat__city_tier_'):]}"
    name = raw_name.replace("num__", "", 1)
    label, unit = _NUMERIC_LABELS.get(name, (name.replace("_", " "), ""))
    if name == "has_bank_account":
        return "Has a bank account" if value else "No bank account"
    if name == "has_collateral":
        return "Has collateral" if value else "No collateral"
    if name == "is_registered_ntn":
        return "Registered with NTN" if value else "Not registered with NTN"
    if isinstance(value, float):
        text = f"{value:,.0f}" if value >= 100 else f"{value:g}"
    else:
        text = f"{value:,}"
    return f"{label} ({text}{(' ' + unit) if unit else ''})"


def risk_band(probability: float) -> str:
    """Map a default probability to a risk band."""
    if probability < LOW_MAX:
        return "Low"
    if probability <= MEDIUM_MAX:
        return "Medium"
    return "High"


def decision_for_band(band: str) -> str:
    """Map a risk band to the lending decision."""
    return BAND_DECISION[band]


def _profile_frame(profile: dict) -> pd.DataFrame:
    """Build the one-row feature frame the model expects."""
    row = {col: profile[col] for col in FEATURE_COLUMNS}
    row["city_tier"] = str(row["city_tier"])
    for col in ("has_bank_account", "has_collateral", "is_registered_ntn"):
        row[col] = int(bool(row[col]))
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def _top_factors(model, profile_frame: pd.DataFrame) -> list[str]:
    """The three features that most drive the score.

    Each feature's contribution is its logistic-regression coefficient
    times its scaled value. The largest positive contributions are the
    reasons the application looks risky; when fewer than three features
    push the risk up, the remaining slots are filled with the strongest
    risk-reducing factors, phrased as such. Inactive one-hot categories
    (e.g. sectors the business is not in) are never listed.
    """
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    transformed = preprocessor.transform(profile_frame)[0]
    contributions = classifier.coef_[0] * transformed
    raw = profile_frame.iloc[0]

    candidates = []  # (contribution, phrase)
    for idx, name in enumerate(feature_names):
        if name.startswith("cat__sector_"):
            if raw["sector"] != name[len("cat__sector_"):]:
                continue  # inactive category — not this business
            value = raw["sector"]
        elif name.startswith("cat__city_tier_"):
            if str(raw["city_tier"]) != name[len("cat__city_tier_"):]:
                continue
            value = raw["city_tier"]
        else:
            value = raw[name.replace("num__", "", 1)]
        candidates.append((contributions[idx], _format_value(name, value)))

    rising = sorted(
        (c for c in candidates if c[0] >= 0), key=lambda c: -c[0]
    )
    lowering = sorted(
        (c for c in candidates if c[0] < 0), key=lambda c: c[0]
    )
    chosen = rising[:3] + lowering[: max(0, 3 - len(rising))]
    factors = []
    for contribution, phrase in chosen:
        if contribution >= 0:
            factors.append(f"{phrase} increases risk")
        else:
            factors.append(f"{phrase} lowers risk")
    return factors


def score_application(profile: dict) -> dict:
    """Score one SME profile.

    Returns ``default_probability`` (0–1), ``risk_band``
    (Low/Medium/High), ``decision`` (Approve/Review/Reject) and the
    ``top_factors`` — three plain-English reasons behind the score.
    """
    model = get_model()
    frame = _profile_frame(profile)
    probability = float(model.predict_proba(frame)[0][1])
    band = risk_band(probability)
    return {
        "default_probability": round(probability, 4),
        "risk_band": band,
        "decision": decision_for_band(band),
        "top_factors": _top_factors(model, frame),
    }


__all__ = [
    "decision_for_band",
    "risk_band",
    "score_application",
]
