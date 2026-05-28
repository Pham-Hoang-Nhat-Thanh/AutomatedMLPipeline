#!/usr/bin/env python3
"""
scripts/rerun_from_task.py
==========================
Rerun the ml_training_pipeline from a specific task onwards.

This uses the Airflow REST API to:
  1. Find the most recent DAG run (or a specific one you pass)
  2. Clear (reset) all tasks from the target task downstream
  3. Airflow then re-executes them automatically

Usage:
    # Rerun from model_training in the latest run
    python scripts/rerun_from_task.py --task model_training

    # Rerun from feature_engineering in a specific run
    python scripts/rerun_from_task.py --task feature_engineering --run-id scheduled__2025-05-15T02:00:00+00:00

    # Dry-run: show what would be cleared without actually doing it
    python scripts/rerun_from_task.py --task data_preprocessing --dry-run

    # List valid task IDs
    python scripts/rerun_from_task.py --list-tasks

Requirements:
    pip install requests
    Airflow webserver must be running at AIRFLOW_BASE_URL (default: http://localhost:8080)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import requests
from requests.auth import HTTPBasicAuth

# ── Config ─────────────────────────────────────────────────────────────────────
AIRFLOW_BASE_URL = os.getenv("AIRFLOW_BASE_URL", "http://localhost:8080")
AIRFLOW_USER     = os.getenv("AIRFLOW_USER", "admin")
AIRFLOW_PASSWORD = os.getenv("AIRFLOW_PASSWORD", "admin")
DAG_ID           = "ml_training_pipeline"

AUTH = HTTPBasicAuth(AIRFLOW_USER, AIRFLOW_PASSWORD)
API  = f"{AIRFLOW_BASE_URL}/api/v1"

# Execution order — used to determine which tasks are downstream of the target
TASK_ORDER = [
    "data_ingestion",
    "data_validation",
    "data_preprocessing",
    "feature_engineering",
    "model_training",
    "model_evaluation",
    "check_threshold",
    "model_registry",
    "notify_below_threshold",
    "notify_completion",
    "pipeline_complete",
]


def api_get(path: str) -> dict:
    resp = requests.get(f"{API}/{path}", auth=AUTH, timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, body: dict) -> dict:
    resp = requests.post(f"{API}/{path}", auth=AUTH, json=body, timeout=10)
    resp.raise_for_status()
    return resp.json()


def get_latest_run_id() -> str:
    """Return the run_id of the most recently started DAG run."""
    data = api_get(f"dags/{DAG_ID}/dagRuns?order_by=-start_date&limit=1")
    runs = data.get("dag_runs", [])
    if not runs:
        print(f"ERROR: No DAG runs found for '{DAG_ID}'. Trigger a run first.")
        sys.exit(1)
    run = runs[0]
    print(f"Latest run: {run['dag_run_id']}  state={run['state']}  start={run['start_date']}")
    return run["dag_run_id"]


def get_task_states(run_id: str) -> dict[str, str]:
    """Return {task_id: state} for every task in the run."""
    data = api_get(f"dags/{DAG_ID}/dagRuns/{run_id}/taskInstances")
    return {ti["task_id"]: ti["state"] for ti in data.get("task_instances", [])}


def get_downstream_tasks(from_task: str) -> list[str]:
    """Return from_task + all tasks that come after it in the pipeline."""
    try:
        idx = TASK_ORDER.index(from_task)
    except ValueError:
        print(f"ERROR: Unknown task '{from_task}'. Use --list-tasks to see valid names.")
        sys.exit(1)
    return TASK_ORDER[idx:]


def clear_tasks(run_id: str, task_ids: list[str], dry_run: bool = False) -> None:
    """Clear (reset) the given task instances so Airflow re-runs them."""
    payload = {
        "dry_run": dry_run,
        "task_ids": task_ids,
        "include_subdags": False,
        "include_parentdag": False,
        "reset_dag_runs": False,
    }
    result = api_post(f"dags/{DAG_ID}/dagRuns/{run_id}/taskInstances/clear", payload)

    cleared = result.get("task_instances", [])
    if dry_run:
        print(f"\n[DRY RUN] Would clear {len(cleared)} task(s):")
    else:
        print(f"\nCleared {len(cleared)} task(s) — Airflow will re-queue them now:")

    for ti in cleared:
        print(f"  • {ti['task_id']:<30} (was: {ti.get('state', '?')})")


def list_tasks() -> None:
    data = api_get(f"dags/{DAG_ID}/tasks")
    tasks = sorted(t["task_id"] for t in data.get("tasks", []))
    print(f"\nTasks in '{DAG_ID}':")
    for t in tasks:
        print(f"  {t}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerun ml_training_pipeline from a specific task.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--task",      "-t", help="Task ID to rerun from (inclusive)")
    parser.add_argument("--run-id",    "-r", help="DAG run_id (defaults to latest)")
    parser.add_argument("--dry-run",   "-n", action="store_true", help="Show what would be cleared without doing it")
    parser.add_argument("--list-tasks","-l", action="store_true", help="List all task IDs and exit")
    args = parser.parse_args()

    if args.list_tasks:
        list_tasks()
        return

    if not args.task:
        parser.print_help()
        sys.exit(1)

    run_id = args.run_id or get_latest_run_id()

    print(f"\nDAG:     {DAG_ID}")
    print(f"Run ID:  {run_id}")
    print(f"Rerun from task: {args.task}")

    # Show current states
    states = get_task_states(run_id)
    print("\nCurrent task states:")
    for tid in TASK_ORDER:
        state = states.get(tid, "not_found")
        icon = {"success": "✅", "failed": "❌", "running": "🔄",
                "upstream_failed": "⛔", "skipped": "⏭"}.get(state, "⬜")
        print(f"  {icon} {tid:<35} {state}")

    downstream = get_downstream_tasks(args.task)
    print(f"\nWill clear: {downstream}")

    if not args.dry_run:
        confirm = input("\nProceed? (y/N): ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return

    clear_tasks(run_id, downstream, dry_run=args.dry_run)

    if not args.dry_run:
        print(f"\n✅ Done. Tasks from '{args.task}' are queued for re-execution.")
        print(f"   Monitor at: {AIRFLOW_BASE_URL}/dags/{DAG_ID}/grid")


if __name__ == "__main__":
    main()
