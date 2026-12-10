"""Generate the synthetic SME credit dataset.

Writes 2,000 deterministic rows (seed 42) to ``data/sme_credit_sample.csv``.
Run from the repo root:

    python scripts/generate_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scorer.data import generate_dataset

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "sme_credit_sample.csv"


def main() -> Path:
    df = generate_dataset(n=2000, seed=42)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT}")
    print(f"Default rate: {df['defaulted'].mean():.1%}")
    return OUTPUT


if __name__ == "__main__":
    main()
