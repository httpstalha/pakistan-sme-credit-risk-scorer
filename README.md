# Pakistan SME Credit Risk Scorer

![CI](https://github.com/httpstalha/pakistan-sme-credit-risk-scorer/actions/workflows/ci.yml/badge.svg)

Score a Pakistani small business for loan default risk in seconds — default probability, risk band, an approve / review / reject decision, and the three factors driving the score, all explained in plain English. No real customer data, no black box: the model is an interpretable logistic regression trained on a synthetic dataset.

## The problem

Pakistan has roughly **5.2 million small and medium enterprises (SMEs)** contributing about **40% of GDP**, yet most of them cannot get a bank loan. The reason is not that they are all risky — it is that banks have no data-driven way to score informal businesses. A kiryana store in Bahawalpur, a small textile unit in Faisalabad or a food stall in Karachi usually has no audited financials, no credit history and no collateral a bank can easily value, so loan officers fall back on gut feel and paperwork. The result: creditworthy businesses are turned away, and risky ones slip through.

This project shows what a fair, explainable first screen could look like:

- **Scores any SME profile** — business age, sector, city tier, revenue, profit, employees, banking history, bill-payment behaviour, past loans and defaults, collateral, owner education and NTN registration.
- **Explains itself** — every score comes with the three factors that moved it most, derived from the model's own coefficients (e.g. "Previous loan defaults (2) increase risk").
- **Decides transparently** — probability < 0.25 is Low risk → Approve, 0.25–0.50 is Medium → Review, above 0.50 is High → Reject.
- **Runs anywhere** — FastAPI service, Streamlit dashboard, CLI, and Docker, all offline with no API keys.

## Contents

- [Features](#features)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [API](#api)
- [CLI](#cli)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Disclaimer](#disclaimer)
- [Author](#author)

## Features

| Feature | Detail |
| --- | --- |
| Explainable model | Logistic regression — coefficients map directly to plain-English reasons |
| Risk bands | Low (< 0.25), Medium (0.25–0.50), High (> 0.50) with Approve / Review / Reject |
| Top factors | 3 human-readable drivers per score, from the model's own coefficients |
| FastAPI service | `/score`, `/health`, `/model-info` with Pydantic validation (bad input → 422) |
| Streamlit dashboard | Fill in a business profile, see the probability, band, decision and reasons |
| CLI | `score`, `train`, `evaluate` subcommands |
| Synthetic dataset | 2,000 deterministic SME profiles (seed 42), 16.4% default rate |
| Offline evaluation | Stratified 80/20 split; logistic regression vs random forest |
| Docker | `Dockerfile` + `docker-compose.yml` (API on 8000, UI on 8501) |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate the dataset (already included in data/, regenerate any time)
python scripts/generate_data.py

# Score a business from the command line
python -m src.cli score --business-age-years 8 --sector retail --city-tier 1 \
  --monthly-revenue-pkr 800000 --monthly-profit-pkr 120000 --employees 12 \
  --years-with-bank 5 --has-bank-account --utility-bills-on-time-pct 95 \
  --previous-loans 1 --previous-defaults 0 --has-collateral \
  --owner-education-years 16 --is-registered-ntn

# Train both models and compare holdout ROC-AUC
python -m src.cli train

# Full evaluation (writes eval/results.json)
python -m src.cli evaluate

# API
uvicorn src.api:app --reload            # http://127.0.0.1:8000/docs

# Dashboard
streamlit run app.py                    # http://localhost:8501
```

## How it works

```
business profile ──► feature frame ──► ColumnTransformer ──► logistic regression
     (14 fields)        (scale numerics,        (StandardScaler + one-hot)
                        one-hot sector/city)
                              │
                              ▼
                    default probability (0–1)
                              │
              ┌───────────────┼───────────────┐
           < 0.25         0.25 – 0.50        > 0.50
            Low             Medium            High
          Approve           Review           Reject
```

The score's reasons come from the model itself: each feature's contribution is its logistic-regression coefficient times its scaled value. The three largest positive contributions are the risk drivers; if fewer than three features push the risk up, the strongest risk-reducing factors fill the remaining slots (e.g. "Utility bills paid on time (98%) lowers risk"). Inactive one-hot categories are never listed — a manufacturing business is never blamed for being wholesale.

The default outcome in the training data is generated from a plausible logistic risk function: young businesses, low revenue, late utility bills, previous defaults, no collateral and no NTN registration raise the risk of default, plus noise. The model is trained on the fly from `data/sme_credit_sample.csv` at first use (2,000 rows — under a second) and cached in memory; no binary model file is stored in the repo.

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Liveness check |
| `GET /model-info` | Model type, features, training rows, default rate |
| `POST /score` | Score one SME application; returns probability, band, decision, top factors |

```bash
curl -X POST "http://127.0.0.1:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "business_age_years": 8,
    "sector": "retail",
    "city_tier": 1,
    "monthly_revenue_pkr": 800000,
    "monthly_profit_pkr": 120000,
    "employees": 12,
    "years_with_bank": 5,
    "has_bank_account": true,
    "utility_bills_on_time_pct": 95,
    "previous_loans": 1,
    "previous_defaults": 0,
    "has_collateral": true,
    "owner_education_years": 16,
    "is_registered_ntn": true
  }'
```

Example response:

```json
{
  "default_probability": 0.0185,
  "risk_band": "Low",
  "decision": "Approve",
  "top_factors": [
    "Business age (8 years) increases risk",
    "Sector: retail increases risk",
    "Years with bank (5 years) increases risk"
  ]
}
```

A risky profile — a 1-year-old agriculture business in a small town, PKR 30,000 monthly revenue, 45% of utility bills on time, 2 previous defaults, no collateral, not NTN-registered — scores 0.98, High risk, Reject, with "Utility bills paid on time (45%) increases risk" and "Previous loan defaults (2) increase risk" as the top factors.

## CLI

```bash
python -m src.cli score --business-age-years 8 --sector retail --city-tier 1 \
  --monthly-revenue-pkr 800000 --monthly-profit-pkr 120000 --employees 12 \
  --years-with-bank 5 --has-bank-account --utility-bills-on-time-pct 95 \
  --previous-loans 1 --previous-defaults 0 --has-collateral \
  --owner-education-years 16 --is-registered-ntn
python -m src.cli train      # holdout ROC-AUC for logistic regression + random forest
python -m src.cli evaluate   # full evaluation, writes eval/results.json
```

## Evaluation

`eval/run_eval.py` uses a stratified 80/20 split (seed 42) and reports metrics at the 0.5 threshold. Results are written to `eval/results.json`.

| Metric | Logistic regression | Random forest |
| --- | --- | --- |
| ROC-AUC | **0.8532** | 0.8213 |
| Accuracy | 0.8650 | 0.8475 |
| Precision | 0.8000 | 0.8571 |
| Recall | 0.2424 | 0.0909 |
| F1 | 0.3721 | 0.1644 |
| Confusion matrix | TN 330, FP 4, FN 50, TP 16 | TN 333, FP 1, FN 60, TP 6 |

Dataset: 2,000 rows, 16.4% default rate (329 defaults). The logistic model slightly beats the random forest on ROC-AUC while staying fully interpretable — the right trade-off for a lending decision, where the reasons matter as much as the number. Recall at the 0.5 threshold is low for both models because defaults are the minority class; in production the decision threshold would be tuned to the lender's cost of a missed default versus a lost customer, and the Medium band already routes borderline cases to human review.

## Project structure

```
.
├── app.py                  # Streamlit dashboard
├── src/
│   ├── api.py              # FastAPI service (/health, /model-info, /score)
│   ├── cli.py              # score / train / evaluate commands
│   └── scorer/
│       ├── data.py         # synthetic dataset generator + CSV loader
│       ├── features.py     # feature frame + ColumnTransformer
│       ├── model.py        # logistic regression + random forest training
│       └── scoring.py      # score_application, risk bands, top factors
├── tests/                  # data, features, model, scoring, API, CLI (37 tests)
├── eval/run_eval.py        # offline evaluation (logistic vs random forest)
├── scripts/generate_data.py
└── data/sme_credit_sample.csv   # 2,000 synthetic SME profiles
```

## Configuration

Copy `.env.example` to `.env` to change the defaults:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SMECREDIT_DATA_DIR` | `data` | Folder for the SME dataset |
| `SMECREDIT_API_PORT` | `8000` | FastAPI port |
| `SMECREDIT_UI_PORT` | `8501` | Streamlit port |
| `SMECREDIT_LOW_MAX` | `0.25` | Probability below which risk is Low |
| `SMECREDIT_MEDIUM_MAX` | `0.50` | Probability up to which risk is Medium |

## Disclaimer

The dataset is **fully synthetic** — generated from a hand-written risk function, not real businesses, real loans or real defaults. This project is a demonstration of explainable credit scoring, **not a licensed credit bureau and not lending advice**. Do not use it to make real lending decisions.

## Author

Muhammad Talha Mazhar — building AI & automation projects with Python.
