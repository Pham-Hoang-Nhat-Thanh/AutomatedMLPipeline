"""
tasks/preprocessing.py
----------------------
Impute → encode → scale. Saves scaler artifact for inference.
"""
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

import yaml
_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)

log = logging.getLogger(__name__)


def preprocess_data(execution_date: str, **context) -> dict:
    ti = context["ti"]
    meta = ti.xcom_pull(task_ids="data_ingestion", key="ingestion_meta")
    staging_dir = Path(meta["raw_path"]).parent

    df = pd.read_parquet(meta["raw_path"])
    num_cols = df.select_dtypes(include="number").columns.drop("target", errors="ignore")

    # 1. Impute numeric with median
    medians = df[num_cols].median()
    df[num_cols] = df[num_cols].fillna(medians)

    # 2. Impute categorical with mode
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 3. One-hot encode
    df = pd.get_dummies(df, columns=list(cat_cols), drop_first=True)

    # 4. Scale numeric features (excluding id, target)
    target_col = CFG["data"].get("target_column", "target")
    id_col     = CFG["data"].get("id_column", "id")
    scale_cols = [c for c in df.select_dtypes(include="number").columns
                  if c not in (id_col, target_col)]
    scaler = StandardScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

    # Persist scaler for inference time
    scaler_path = staging_dir / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    out_path = staging_dir / "preprocessed.parquet"
    df.to_parquet(out_path, index=False)
    log.info("Preprocessed %d rows, %d features → %s", len(df), len(scale_cols), out_path)

    result = {
        "preprocessed_path": str(out_path),
        "scaler_path":       str(scaler_path),
        "n_rows":            len(df),
        "feature_cols":      scale_cols,
    }
    ti.xcom_push(key="preprocessing_result", value=result)
    return result
