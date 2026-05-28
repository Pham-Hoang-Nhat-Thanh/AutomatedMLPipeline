"""
dags/ml_pipeline_event_trigger.py
===================================
Event-based trigger for ml_training_pipeline.

Two trigger modes (both defined here):

  MODE A — FileSensor
    Watches a "drop zone" directory for a new data file.
    When data/inbox/new_data.parquet appears → triggers ml_training_pipeline.

  MODE B — Airflow Dataset (push-based, Airflow 2.4+)
    Any upstream DAG that writes to the Dataset "file://data/inbox/new_data.parquet"
    will automatically schedule this DAG.

Drop a file to trigger manually:
    cp your_data.parquet data/inbox/new_data.parquet
    # or inside Docker:
    docker-compose exec airflow-scheduler \
        cp /opt/airflow/data/raw/dataset.parquet /opt/airflow/data/inbox/new_data.parquet
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG, Dataset
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sensors.filesystem import FileSensor

INBOX_PATH = "/opt/airflow/data/inbox/new_data.parquet"
INBOX_DATASET = Dataset(f"file://{INBOX_PATH}")



# ── Helper ────────────────────────────────────────────────────────────────────

def _move_inbox_file(inbox_path: str, **context) -> None:
    """
    Move the newly arrived file from inbox → data/raw/dataset.parquet
    and delete the inbox copy so the FileSensor re-arms for the next delivery.
    """
    import shutil
    from pathlib import Path

    src = Path(inbox_path)
    dst = Path("/opt/airflow/data/raw/dataset.parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, dst)
    src.unlink()                          # re-arm the sensor
    print(f"Moved {src} → {dst}")
    print(f"Inbox cleared. Sensor will re-arm for next delivery.")

# ── Mode A: FileSensor DAG ────────────────────────────────────────────────────
# Polls the inbox directory every 30 s; triggers ml_training_pipeline when file lands.

with DAG(
    dag_id="ml_pipeline_file_sensor_trigger",
    description="Watch inbox folder → trigger ml_training_pipeline when new data arrives",
    schedule="@continuous",          # keep the sensor running permanently
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "trigger", "event"],
    default_args={
        "owner": "ml-team",
        "retries": 0,
    },
) as dag_sensor:

    wait_for_file = FileSensor(
        task_id="wait_for_new_data_file",
        filepath=INBOX_PATH,
        fs_conn_id="fs_default",          # Airflow Connection id (type=File System, host=/)
        poke_interval=30,                 # check every 30 seconds
        timeout=60 * 60 * 24,            # give up after 24 h if nothing arrives
        mode="reschedule",               # release the worker slot between pokes
        doc_md=(
            "Waits for a Parquet file at data/inbox/new_data.parquet. "
            "Drop a file there to trigger the training pipeline."
        ),
    )

    move_file = PythonOperator(
        task_id="move_file_to_raw",
        python_callable=_move_inbox_file,
        op_kwargs={"inbox_path": INBOX_PATH},
        doc_md="Move the file from inbox to data/raw/ and remove inbox copy to re-arm the sensor.",
    )

    trigger_training = TriggerDagRunOperator(
        task_id="trigger_ml_training_pipeline",
        trigger_dag_id="ml_training_pipeline",
        conf={"triggered_by": "file_sensor", "source_file": INBOX_PATH},
        wait_for_completion=False,        # fire-and-forget; monitor via Airflow UI
        doc_md="Triggers the main training DAG with event metadata passed via conf.",
    )

    wait_for_file >> move_file >> trigger_training


# ── Mode B: Dataset-based DAG (declarative, Airflow 2.4+) ────────────────────
# Any DAG that produces INBOX_DATASET will automatically schedule this DAG.
# Example: an upstream ETL DAG that writes to the same path.

with DAG(
    dag_id="ml_pipeline_dataset_trigger",
    description="Triggered automatically when the inbox Dataset is updated by an upstream DAG",
    schedule=[INBOX_DATASET],            # Airflow 2.4+ Dataset scheduling
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "trigger", "event", "dataset"],
    default_args={
        "owner": "ml-team",
        "retries": 0,
    },
) as dag_dataset:

    trigger_from_dataset = TriggerDagRunOperator(
        task_id="trigger_ml_training_pipeline",
        trigger_dag_id="ml_training_pipeline",
        conf={"triggered_by": "dataset_event", "source_dataset": INBOX_PATH},
        wait_for_completion=False,
    )


