"""Command-line interface for the SME credit-risk scorer.

Usage:
    python -m src.cli score --business-age-years 8 --sector retail \\
        --city-tier 1 --monthly-revenue-pkr 800000 --monthly-profit-pkr 120000 \\
        --employees 12 --years-with-bank 5 --has-bank-account \\
        --utility-bills-on-time-pct 95 --previous-loans 1 --previous-defaults 0 \\
        --has-collateral --owner-education-years 16 --is-registered-ntn
    python -m src.cli train      # holdout ROC-AUC for logistic + random forest
    python -m src.cli evaluate   # full offline evaluation, writes eval/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scorer.data import load_data
from scorer.model import train_model, train_random_forest
from scorer.scoring import score_application


def _score_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("score", help="Score one SME application and print JSON")
    p.add_argument("--business-age-years", type=int, required=True)
    p.add_argument(
        "--sector",
        required=True,
        choices=["retail", "manufacturing", "services", "agriculture", "wholesale", "food"],
    )
    p.add_argument("--city-tier", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--monthly-revenue-pkr", type=float, required=True)
    p.add_argument("--monthly-profit-pkr", type=float, required=True)
    p.add_argument("--employees", type=int, required=True)
    p.add_argument("--years-with-bank", type=int, default=0)
    p.add_argument("--has-bank-account", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--utility-bills-on-time-pct", type=float, required=True)
    p.add_argument("--previous-loans", type=int, default=0)
    p.add_argument("--previous-defaults", type=int, default=0)
    p.add_argument("--has-collateral", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--owner-education-years", type=int, default=12)
    p.add_argument("--is-registered-ntn", action=argparse.BooleanOptionalAction, default=False)


def _cmd_score(args: argparse.Namespace) -> int:
    profile = {
        "business_age_years": args.business_age_years,
        "sector": args.sector,
        "city_tier": args.city_tier,
        "monthly_revenue_pkr": args.monthly_revenue_pkr,
        "monthly_profit_pkr": args.monthly_profit_pkr,
        "employees": args.employees,
        "years_with_bank": args.years_with_bank,
        "has_bank_account": args.has_bank_account,
        "utility_bills_on_time_pct": args.utility_bills_on_time_pct,
        "previous_loans": args.previous_loans,
        "previous_defaults": args.previous_defaults,
        "has_collateral": args.has_collateral,
        "owner_education_years": args.owner_education_years,
        "is_registered_ntn": args.is_registered_ntn,
    }
    print(json.dumps(score_application(profile), indent=2))
    return 0


def _cmd_train(_args: argparse.Namespace) -> int:
    from eval.run_eval import holdout_metrics

    df = load_data()
    for name, trainer in (
        ("logistic_regression", train_model),
        ("random_forest", train_random_forest),
    ):
        metrics = holdout_metrics(df, trainer, name)
        print(f"{name}: ROC-AUC {metrics['roc_auc']:.4f} "
              f"(accuracy {metrics['accuracy']:.4f}, "
              f"n_test {metrics['n_test']})")
    return 0


def _cmd_evaluate(_args: argparse.Namespace) -> int:
    from eval.run_eval import main as run_eval_main

    results = run_eval_main()
    for name, metrics in results["models"].items():
        print(f"{name}: ROC-AUC {metrics['roc_auc']:.4f}")
    print(f"Results written to {results['results_path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sme-credit-scorer",
        description="Score Pakistani SME loan applications for credit risk.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _score_parser(sub)
    sub.add_parser("train", help="Train both models and print holdout ROC-AUC")
    sub.add_parser("evaluate", help="Run the full evaluation and write eval/results.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "score":
        return _cmd_score(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    raise AssertionError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
