#!/usr/bin/env python3
"""
scripts/generate_data.py
========================
Generate a realistic binary-classification dataset and save it
as data/raw/dataset.parquet — the default input for the pipeline.

Usage:
    # Default: 100,000 rows
    python scripts/generate_data.py

    # Custom size and seed
    python scripts/generate_data.py --rows 500000 --seed 99

    # Save to a custom path
    python scripts/generate_data.py --output /tmp/my_data.parquet

    # Preview only (don't save)
    python scripts/generate_data.py --preview

Requirements:
    pip install pandas numpy pyarrow scikit-learn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def generate(n_rows: int = 100_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic binary classification dataset.

    Features:
      feature_a–d : numeric (continuous)
      feature_e   : numeric (integer-valued, e.g. count)
      feature_c   : categorical (X, Y, Z)
      cat_b       : categorical (low, medium, high)
      target      : binary label (0 or 1), class ratio ~60/40
    """
    rng = np.random.default_rng(seed)

    # Core numeric features with real class-separation signal
    X, y = make_classification(
        n_samples=n_rows,
        n_features=5,
        n_informative=4,
        n_redundant=1,
        n_clusters_per_class=2,
        weights=[0.6, 0.4],           # slight class imbalance
        flip_y=0.03,                  # 3% label noise
        random_state=seed,
    )

    df = pd.DataFrame(X, columns=["feature_a", "feature_b", "feature_d", "feature_f", "feature_g"])
    df["feature_b"] = df["feature_b"] * 10 + 50          # scale to 0–100 range
    df["feature_e"] = rng.integers(1, 20, n_rows).astype(float)
    df["feature_c"] = rng.choice(["X", "Y", "Z"], n_rows, p=[0.5, 0.3, 0.2])
    df["cat_b"]     = rng.choice(["low", "medium", "high"], n_rows, p=[0.3, 0.5, 0.2])
    df["target"]    = y
    df.insert(0, "id", range(n_rows))

    # Inject realistic nulls (2–4% per numeric column)
    for col in ["feature_a", "feature_b", "feature_d"]:
        null_idx = rng.choice(n_rows, size=int(n_rows * rng.uniform(0.02, 0.04)), replace=False)
        df.loc[null_idx, col] = None

    # Reorder columns cleanly
    df = df[["id", "feature_a", "feature_b", "feature_c", "feature_d",
             "feature_e", "feature_f", "feature_g", "cat_b", "target"]]

    return df


def preview(df: pd.DataFrame) -> None:
    print(f"\nShape : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\nTarget distribution:\n{df['target'].value_counts(normalize=True).round(3).to_string()}")
    print(f"\nNull counts:\n{df.isnull().sum().to_string()}")
    print(f"\nDtypes:\n{df.dtypes.to_string()}")
    print(f"\nFirst 5 rows:\n{df.head().to_string()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample ML training data")
    parser.add_argument("--rows",    "-n", type=int,  default=100_000, help="Number of rows (default 100000)")
    parser.add_argument("--seed",    "-s", type=int,  default=42,      help="Random seed (default 42)")
    parser.add_argument("--output",  "-o", type=str,  default=None,    help="Output path (default data/raw/dataset.parquet)")
    parser.add_argument("--preview", "-p", action="store_true",        help="Print stats and exit, don't save")
    args = parser.parse_args()

    print(f"Generating {args.rows:,} rows (seed={args.seed})...")
    df = generate(n_rows=args.rows, seed=args.seed)

    if args.preview:
        preview(df)
        return

    out = Path(args.output) if args.output else Path(__file__).parent.parent / "data" / "raw" / "dataset.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    preview(df)
    print(f"\nSaved → {out}  ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
