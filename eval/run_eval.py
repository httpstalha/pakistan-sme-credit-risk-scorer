"""Offline evaluation for the SME credit-risk scorer.

Stratified 80/20 split (seed 42), trains the logistic-regression model and
a random-forest comparison, and reports ROC-AUC, accuracy, precision,
recall, F1 (at the 0.5 threshold) and the confusion matrix for each.
Results are printed and written to ``eval/results.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from scorer.data import load_data
from scorer.features import build_features
from scorer.model import train_model, train_random_forest

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split of the raw frame."""
    return train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["defaulted"]
    )


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Metrics for a fitted model on the holdout set (threshold 0.5)."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def holdout_metrics(df: pd.DataFrame, trainer, name: str) -> dict:
    """Split, train with ``trainer`` and evaluate on the holdout set."""
    train_df, test_df = split_data(df)
    model = trainer(train_df)
    X_test, y_test = build_features(test_df)
    metrics = evaluate_model(model, X_test, y_test)
    metrics["n_train"] = int(len(train_df))
    metrics["n_test"] = int(len(test_df))
    metrics["test_default_rate"] = round(float(test_df["defaulted"].mean()), 4)
    return metrics


def run_evaluation() -> dict:
    """Train both models, evaluate, write ``eval/results.json``."""
    df = load_data()
    models = {
        "logistic_regression": holdout_metrics(df, train_model, "logistic_regression"),
        "random_forest": holdout_metrics(df, train_random_forest, "random_forest"),
    }
    results = {
        "dataset": "data/sme_credit_sample.csv",
        "n_rows": int(len(df)),
        "default_rate": round(float(df["defaulted"].mean()), 4),
        "split": {"test_size": 0.2, "seed": 42, "stratified": True},
        "threshold": 0.5,
        "models": models,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["results_path"] = str(RESULTS_PATH)
    return results


def main() -> dict:
    results = run_evaluation()
    print(f"Dataset: {results['n_rows']} rows, default rate {results['default_rate']:.1%}")
    for name, metrics in results["models"].items():
        print(
            f"{name}: ROC-AUC {metrics['roc_auc']:.4f}, "
            f"accuracy {metrics['accuracy']:.4f}, "
            f"precision {metrics['precision']:.4f}, "
            f"recall {metrics['recall']:.4f}, F1 {metrics['f1']:.4f}"
        )
        print(f"  confusion matrix: {metrics['confusion_matrix']}")
    print(f"Results written to {RESULTS_PATH}")
    return results


if __name__ == "__main__":
    main()
