"""Tests for the command-line interface."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCORE_ARGS = [
    "score",
    "--business-age-years", "15",
    "--sector", "manufacturing",
    "--city-tier", "1",
    "--monthly-revenue-pkr", "2000000",
    "--monthly-profit-pkr", "500000",
    "--employees", "40",
    "--years-with-bank", "12",
    "--has-bank-account",
    "--utility-bills-on-time-pct", "98",
    "--previous-loans", "1",
    "--previous-defaults", "0",
    "--has-collateral",
    "--owner-education-years", "16",
    "--is-registered-ntn",
]


def _run_cli(args):
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_cli_score_exits_zero_and_prints_valid_json():
    result = _run_cli(SCORE_ARGS)
    assert result.returncode == 0, result.stderr
    body = json.loads(result.stdout)
    assert body["risk_band"] == "Low"
    assert body["decision"] == "Approve"
    assert 0.0 <= body["default_probability"] <= 1.0
    assert len(body["top_factors"]) == 3


def test_cli_train_prints_roc_auc():
    result = _run_cli(["train"])
    assert result.returncode == 0, result.stderr
    assert "logistic_regression: ROC-AUC" in result.stdout
    assert "random_forest: ROC-AUC" in result.stdout


def test_cli_score_missing_required_flag_fails():
    result = _run_cli(["score", "--sector", "retail"])
    assert result.returncode != 0
