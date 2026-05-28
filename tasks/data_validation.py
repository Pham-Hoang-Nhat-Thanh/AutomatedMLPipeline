"""
tasks/data_validation.py
------------------------
Schema checks, null rate checks, class balance warning.
Raises ValueError on failure — Airflow retries automatically.
"""
import logging
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger(__name__)

_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)


def validate_data(execution_date: str, **context) -> dict:
    _check_injection(context)
    ti = context["ti"]
    meta = ti.xcom_pull(task_ids="data_ingestion", key="ingestion_meta")
    df = pd.read_parquet(meta["raw_path"])

    errors = []
    expected_cols = set(CFG["data"]["expected_columns"])
    actual_cols   = set(df.columns)

    # 1. Schema
    missing = expected_cols - actual_cols
    if missing:
        errors.append(f"Missing columns: {missing}")

    # 2. Null rates
    max_null = CFG["data"]["max_null_rate"]
    null_rates = df.isnull().mean()
    bad_nulls = null_rates[null_rates > max_null]
    for col, rate in bad_nulls.items():
        errors.append(f"Column '{col}' null rate {rate:.1%} > threshold {max_null:.1%}")

    # 3. Target column must exist and be binary
    if "target" in df.columns:
        unique_targets = set(df["target"].dropna().unique())
        if not unique_targets.issubset({0, 1}):
            errors.append(f"Target column has unexpected values: {unique_targets}")
    else:
        errors.append("Column 'target' is missing")

    if errors:
        raise ValueError("Data validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    # 4. Class balance (warning only)
    balance = df["target"].value_counts(normalize=True).to_dict()
    min_class_ratio = min(balance.values())
    if min_class_ratio < 0.10:
        log.warning("Severe class imbalance detected: %s", balance)

    result = {
        "n_rows":      len(df),
        "null_rates":  null_rates.to_dict(),
        "balance":     balance,
        "schema_ok":   True,
    }
    log.info("Validation passed. rows=%d  max_null=%.3f  balance=%s",
             len(df), null_rates.max(), balance)
    ti.xcom_push(key="validation_result", value=result)
    return result


# ── Failure injection hook (for experimental proof / testing) ──────────────────
# Set DAG run conf: {"inject_failure_on_validation": N}
# The task will raise on attempts < N, then succeed.
# N=0  → never fail (normal run)
# N=2  → fail on attempt 1, succeed on attempt 2  (proves retry)
# N=99 → always fail, exhausts all retries         (proves upstream_failed)

def _check_injection(context: dict) -> None:
    ti = context["ti"]
    dag_run = context.get("dag_run")
    conf = (dag_run.conf if dag_run else {}) or {}
    fail_until_attempt = int(conf.get("inject_failure_on_validation", 0))
    if fail_until_attempt > 0 and ti.try_number < fail_until_attempt:
        raise RuntimeError(
            f"[INJECTED FAILURE] attempt {ti.try_number}/{fail_until_attempt} — "
            "will retry automatically. This proves Airflow retry behaviour."
        )
