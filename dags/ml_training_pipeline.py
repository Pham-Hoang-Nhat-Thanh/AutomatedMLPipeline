"""
ml_training_pipeline.py — Apache Airflow DAG
=============================================

L1  data_ingestion
L2  data_validation
L3  data_preprocessing  ║  feature_engineering   (parallel)
L4  model_training
L5  model_evaluation
L6  model_registry      ║  notify_completion      (parallel)
"""

from __future__ import annotations
from datetime import datetime, timedelta
from pathlib import Path
import yaml

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator, ExternalPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

def _get_python_path() -> str:
    try:
        with open("/opt/airflow/data/ml_gpu_env_ready") as f:
            return f.read().strip()
    except FileNotFoundError:
        import sys
        return sys.executable

from tasks.callbacks import on_task_failure, on_task_retry
from tasks.data_ingestion import ingest_data
from tasks.data_validation import validate_data
from tasks.preprocessing import preprocess_data
from tasks.feature_engineering import engineer_features
from tasks.model_training import train_model
from tasks.model_evaluation import evaluate_model, check_threshold
from tasks.model_registry import register_model
from tasks.notifications import notify_success, notify_failure

# ── Load config ────────────────────────────────────────────────────────────────
_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)

R = CFG["retries"]

DEFAULT_ARGS = {
    "owner": CFG["pipeline"]["owner"],
    "depends_on_past": False,
    "email": [CFG["notifications"]["email"]],
    "email_on_failure": CFG["notifications"]["email_on_failure"],
    "email_on_retry": False,
    "retries": R["default"],
    "retry_delay": timedelta(minutes=R["retry_delay_minutes"]),
    "retry_exponential_backoff": R["exponential_backoff"],
    "max_retry_delay": timedelta(minutes=R["max_retry_delay_minutes"]),
    "execution_timeout": timedelta(hours=2),
    "on_failure_callback": on_task_failure,
    "on_retry_callback":   on_task_retry,
}

# ── DAG ────────────────────────────────────────────────────────────────────────
with DAG(
    dag_id=CFG["pipeline"]["name"],
    default_args=DEFAULT_ARGS,
    description="Automated end-to-end ML model training pipeline",
    schedule=CFG["pipeline"]["schedule"],
    start_date=datetime(2025, 1, 1),
    catchup=CFG["pipeline"]["catchup"],
    max_active_runs=CFG["pipeline"]["max_active_runs"],
    tags=CFG["pipeline"]["tags"],
    params={
        "model_type":          CFG["model"]["type"],
        "accuracy_threshold":  CFG["model"]["accuracy_threshold"],
        "force_retrain":       False,
    },
    doc_md=__doc__,
) as dag:

    t_ingest = PythonOperator(
        task_id="data_ingestion",
        python_callable=ingest_data,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_validate = PythonOperator(
        task_id="data_validation",
        python_callable=validate_data,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_preprocess = PythonOperator(
        task_id="data_preprocessing",
        python_callable=preprocess_data,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_features = PythonOperator(
        task_id="feature_engineering",
        python_callable=engineer_features,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_train = ExternalPythonOperator(
        task_id="model_training",
        python=_get_python_path(),
        python_callable=train_model,
        op_kwargs={
            "model_type": "{{ params.model_type }}",
            "execution_date": "{{ ds }}",
            "preprocessed_path": "{{ ti.xcom_pull(task_ids='data_preprocessing', key='preprocessing_result')['preprocessed_path'] }}",
        },
        retries=3,
        retry_delay=timedelta(minutes=2),
    )

    t_evaluate = PythonOperator(
        task_id="model_evaluation",
        python_callable=evaluate_model,
        op_kwargs={
            "execution_date": "{{ ds }}",
            "threshold": "{{ params.accuracy_threshold }}",
        },
    )

    t_branch = BranchPythonOperator(
        task_id="check_threshold",
        python_callable=check_threshold,
        op_kwargs={
            "execution_date": "{{ ds }}",
            "threshold": "{{ params.accuracy_threshold }}",
        },
    )

    t_register = PythonOperator(
        task_id="model_registry",
        python_callable=register_model,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_notify_fail = PythonOperator(
        task_id="notify_below_threshold",
        python_callable=notify_failure,
        op_kwargs={"execution_date": "{{ ds }}"},
    )

    t_notify_ok = PythonOperator(
        task_id="notify_completion",
        python_callable=notify_success,
        op_kwargs={"execution_date": "{{ ds }}"},
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    t_done = EmptyOperator(
        task_id="pipeline_complete",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    # ── Dependency graph ───────────────────────────────────────────────────────
    t_ingest >> t_validate >> [t_preprocess, t_features] >> t_train
    t_train >> t_evaluate >> t_branch
    t_branch >> [t_register, t_notify_fail]
    t_register >> t_notify_ok
    t_notify_fail >> t_notify_ok
    t_notify_ok >> t_done
