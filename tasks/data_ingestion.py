"""
tasks/data_ingestion.py
-----------------------
Load raw data from disk (or swap in S3/DB logic).
Results pushed to XCom so downstream tasks can read them.
"""
import logging
import os
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger(__name__)

_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)


def ingest_data(execution_date: str, **context) -> dict:
    ti = context["ti"]

    staging_dir = Path(CFG["data"]["staging_dir"]) / execution_date
    staging_dir.mkdir(parents=True, exist_ok=True)
    raw_out = staging_dir / "raw.parquet"

    source_str = CFG["data"].get("source_path", "").strip()
    source = Path(source_str) if source_str else None

    if source and source.exists():
        log.info("Loading user dataset from %s", source)
        df = pd.read_parquet(source)
    elif source and not source.exists():
        raise FileNotFoundError(
            f"source_path '{source}' set in pipeline_config.yaml does not exist. "
            "Fix the path or leave it blank to use synthetic data."
        )
    else:
        # Fallback: generate synthetic data so the pipeline runs end-to-end
        log.warning("Source file not found at %s — generating synthetic data", source)
        import numpy as np
        rng = np.random.default_rng(seed=int(execution_date.replace("-", "")))
        n = 50_000
        df = pd.DataFrame({
            "id":        range(n),
            "feature_a": rng.normal(0, 1, n),
            "feature_b": rng.uniform(0, 100, n),
            "feature_c": rng.choice(["X", "Y", "Z"], n),
            "feature_d": rng.normal(5, 2, n),
            "feature_e": rng.integers(1, 10, n).astype(float),
            "target":    rng.integers(0, 2, n),
        })
        # Inject realistic nulls
        null_mask = rng.random((n, 3)) < 0.02
        df.loc[null_mask[:, 0], "feature_a"] = None
        df.loc[null_mask[:, 1], "feature_b"] = None
        df.loc[null_mask[:, 2], "feature_d"] = None

    df.to_parquet(raw_out, index=False)
    log.info("Ingested %d rows → %s", len(df), raw_out)

    meta = {
        "raw_path":       str(raw_out),
        "n_rows":         len(df),
        "columns":        list(df.columns),
        "execution_date": execution_date,
    }
    ti.xcom_push(key="ingestion_meta", value=meta)
    return meta
