"""
tasks/feature_engineering.py
-----------------------------
Build derived features on top of raw data.
Runs in parallel with preprocessing (both read raw, write independently).
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def engineer_features(execution_date: str, **context) -> dict:
    ti = context["ti"]
    meta = ti.xcom_pull(task_ids="data_ingestion", key="ingestion_meta")
    staging_dir = Path(meta["raw_path"]).parent

    df = pd.read_parquet(meta["raw_path"])

    # ── Add your domain-specific features below ────────────────────────────────

    # Interaction term
    if "feature_a" in df.columns and "feature_b" in df.columns:
        df["feat_ab_product"]   = df["feature_a"] * df["feature_b"]
        df["feat_ab_ratio"]     = df["feature_a"] / (df["feature_b"].replace(0, np.nan) + 1e-6)

    # Binning
    if "feature_b" in df.columns:
        df["feature_b_bin"] = pd.cut(df["feature_b"].fillna(df["feature_b"].median()), bins=10, labels=False).astype(float)

    # Rolling statistics (meaningful for time-sorted data)
    if "feature_a" in df.columns:
        df = df.sort_values("id").reset_index(drop=True)
        df["feat_a_roll_mean_5"]  = df["feature_a"].rolling(5,  min_periods=1).mean()
        df["feat_a_roll_std_5"]   = df["feature_a"].rolling(5,  min_periods=1).std().fillna(0)
        df["feat_a_roll_mean_20"] = df["feature_a"].rolling(20, min_periods=1).mean()

    # Polynomial feature
    if "feature_d" in df.columns:
        df["feature_d_sq"] = df["feature_d"] ** 2

    # ──────────────────────────────────────────────────────────────────────────

    out_path = staging_dir / "features.parquet"
    df.to_parquet(out_path, index=False)

    new_cols = [c for c in df.columns if c.startswith("feat_") or c.endswith(("_bin", "_sq"))]
    log.info("Feature engineering: added %d features → %s", len(new_cols), out_path)

    result = {
        "features_path":  str(out_path),
        "n_new_features": len(new_cols),
        "new_feature_names": new_cols,
    }
    ti.xcom_push(key="feature_result", value=result)
    return result
