#!/usr/bin/env python3
"""
scripts/status_monitor.py
=========================
Track DAG and task states via the Airflow REST API.
Prints a live-updating status table to the terminal.

Usage:
    # Show status of the latest run (one-shot)
    python scripts/status_monitor.py

    # Watch live, refresh every 10 seconds
    python scripts/status_monitor.py --watch

    # Show last N runs summary
    python scripts/status_monitor.py --history 5

    # Show status of a specific run
    python scripts/status_monitor.py --run-id scheduled__2025-05-15T02:00:00+00:00

Requirements:
    pip install requests
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone

import requests
from requests.auth import HTTPBasicAuth

AIRFLOW_BASE_URL = os.getenv("AIRFLOW_BASE_URL", "http://localhost:8080")
AIRFLOW_USER     = os.getenv("AIRFLOW_USER", "admin")
AIRFLOW_PASSWORD = os.getenv("AIRFLOW_PASSWORD", "admin")
DAG_ID           = "ml_training_pipeline"

AUTH = HTTPBasicAuth(AIRFLOW_USER, AIRFLOW_PASSWORD)
API  = f"{AIRFLOW_BASE_URL}/api/v1"

STATE_ICONS = {
    "success":         "✅ success",
    "failed":          "❌ failed",
    "running":         "🔄 running",
    "upstream_failed": "⛔ upstream_failed",
    "skipped":         "⏭  skipped",
    "queued":          "⏳ queued",
    "scheduled":       "📅 scheduled",
    "deferred":        "💤 deferred",
    "removed":         "🗑  removed",
    "restarting":      "🔁 restarting",
    None:              "⬜ none",
}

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


def get_runs(limit: int = 10) -> list[dict]:
    data = api_get(f"dags/{DAG_ID}/dagRuns?order_by=-start_date&limit={limit}")
    return data.get("dag_runs", [])


def get_task_instances(run_id: str) -> list[dict]:
    data = api_get(f"dags/{DAG_ID}/dagRuns/{run_id}/taskInstances")
    return data.get("task_instances", [])


def duration_str(start: str | None, end: str | None) -> str:
    if not start:
        return "—"
    fmt = "%Y-%m-%dT%H:%M:%S.%f%z"
    try:
        s = datetime.strptime(start[:26] + "+00:00", fmt)
        e = datetime.strptime(end[:26]   + "+00:00", fmt) if end else datetime.now(timezone.utc)
        secs = int((e - s).total_seconds())
        return f"{secs // 60}m {secs % 60}s"
    except Exception:
        return "—"


def print_run_status(run: dict, task_instances: list[dict]) -> None:
    run_id    = run["dag_run_id"]
    state     = run["state"]
    start     = run.get("start_date", "")
    end       = run.get("end_date", "")
    triggered = run.get("run_type", "")
    conf      = run.get("conf") or {}

    print()
    print("━" * 68)
    print(f"  DAG      : {DAG_ID}")
    print(f"  Run ID   : {run_id}")
    print(f"  State    : {STATE_ICONS.get(state, state)}")
    print(f"  Trigger  : {triggered}" + (f"  conf={conf}" if conf else ""))
    print(f"  Started  : {start}")
    print(f"  Duration : {duration_str(start, end)}")
    print("━" * 68)
    print(f"  {'TASK':<35} {'STATE':<22} {'TRIES':<7} {'DURATION'}")
    print("  " + "─" * 65)

    ti_map = {ti["task_id"]: ti for ti in task_instances}

    for task_id in TASK_ORDER:
        ti = ti_map.get(task_id)
        if ti is None:
            print(f"  {'  ' + task_id:<35} {'⬜ not started':<22} {'—':<7} —")
            continue

        state_str = STATE_ICONS.get(ti["state"], ti.get("state", "?"))
        tries     = f"{ti['try_number']}/{ti['max_tries'] + 1}"
        dur       = duration_str(ti.get("start_date"), ti.get("end_date"))
        indent    = "    " if task_id in ("data_preprocessing", "feature_engineering",
                                          "model_registry", "notify_below_threshold",
                                          "notify_completion", "pipeline_complete",
                                          "check_threshold") else "  "
        print(f"  {indent + task_id:<35} {state_str:<22} {tries:<7} {dur}")

    # Summary counts
    counts: dict[str, int] = {}
    for ti in task_instances:
        s = ti.get("state") or "none"
        counts[s] = counts.get(s, 0) + 1
    summary = "  ".join(f"{STATE_ICONS.get(s, s)}: {n}" for s, n in sorted(counts.items()))
    print("  " + "─" * 65)
    print(f"  {summary}")
    print("━" * 68)


def print_history(runs: list[dict]) -> None:
    print()
    print("━" * 68)
    print(f"  {'RUN ID':<45} {'STATE':<16} {'DURATION'}")
    print("  " + "─" * 65)
    for run in runs:
        state    = run.get("state", "?")
        icon     = STATE_ICONS.get(state, state)
        dur      = duration_str(run.get("start_date"), run.get("end_date"))
        run_id   = run["dag_run_id"]
        print(f"  {run_id:<45} {icon:<16} {dur}")
    print("━" * 68)


def show_latest(run_id: str | None = None) -> dict:
    if run_id:
        run = api_get(f"dags/{DAG_ID}/dagRuns/{run_id}")
    else:
        runs = get_runs(limit=1)
        if not runs:
            print(f"No runs found for '{DAG_ID}'.")
            sys.exit(1)
        run = runs[0]
    tis = get_task_instances(run["dag_run_id"])
    print_run_status(run, tis)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor ml_training_pipeline status")
    parser.add_argument("--watch",   "-w", action="store_true", help="Refresh every N seconds")
    parser.add_argument("--interval","-i", type=int, default=10,  help="Refresh interval seconds (default 10)")
    parser.add_argument("--history", "-n", type=int,             help="Show last N run summaries")
    parser.add_argument("--run-id",  "-r",                       help="Specific run_id to inspect")
    args = parser.parse_args()

    if args.history:
        runs = get_runs(limit=args.history)
        print_history(runs)
        return

    if args.watch:
        print(f"Watching '{DAG_ID}' — refreshing every {args.interval}s. Ctrl+C to stop.")
        try:
            while True:
                print("\033[2J\033[H", end="")   # clear screen
                run = show_latest(args.run_id)
                if run.get("state") not in ("running", "queued"):
                    print(f"\n  Pipeline is {run['state']}. Stopping watch.")
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        show_latest(args.run_id)


if __name__ == "__main__":
    main()
