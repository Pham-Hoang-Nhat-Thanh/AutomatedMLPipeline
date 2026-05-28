"""
tasks/callbacks.py
------------------
on_failure_callback and on_retry_callback for the Airflow DAG.

These are called automatically by Airflow on every retry and failure,
giving you visible, structured proof of retry behaviour in the logs
and (optionally) in a Slack message.

Usage in DAG default_args:
    from tasks.callbacks import on_task_failure, on_task_retry

    DEFAULT_ARGS = {
        ...
        "on_failure_callback": on_task_failure,
        "on_retry_callback":   on_task_retry,
    }
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime

log = logging.getLogger(__name__)


# ── Shared Slack helper ───────────────────────────────────────────────────────

def _slack(message: str) -> None:
    webhook = os.getenv("SLACK_WEBHOOK_URL", "")
    if not webhook:
        return
    try:
        data = json.dumps({"text": message}).encode()
        req = urllib.request.Request(
            webhook, data=data,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=8)
    except Exception as exc:
        log.warning("Slack alert failed (non-fatal): %s", exc)


# ── Callbacks ─────────────────────────────────────────────────────────────────

def on_task_retry(context: dict) -> None:
    """
    Called by Airflow before each retry attempt.
    Logs structured retry info and sends a Slack warning.
    """
    ti = context.get("task_instance") or context.get("ti")
    exception = context.get("exception", "unknown error")
    attempt   = ti.try_number          # attempt number ABOUT TO start

    log.warning(
        "RETRY  dag=%s  task=%s  run_id=%s  attempt=%d/%d  error=%s",
        ti.dag_id, ti.task_id, ti.run_id,
        attempt, ti.max_tries + 1, exception,
    )

    _slack(
        f":warning: *Retry* `{ti.dag_id}.{ti.task_id}`\n"
        f">Attempt {attempt}/{ti.max_tries + 1} · run `{ti.run_id}`\n"
        f">Error: `{str(exception)[:200]}`"
    )


def on_task_failure(context: dict) -> None:
    """
    Called by Airflow when a task exhausts all retries and permanently fails.
    Logs the failure with full context and sends a Slack alert.

    Downstream tasks that depend on this task will be set to UPSTREAM_FAILED
    by Airflow automatically — they will NOT execute.
    """
    ti = context.get("task_instance") or context.get("ti")
    exception = context.get("exception", "unknown error")
    log_url   = ti.log_url

    log.error(
        "FAILED  dag=%s  task=%s  run_id=%s  tries=%d  error=%s  log=%s",
        ti.dag_id, ti.task_id, ti.run_id,
        ti.try_number, exception, log_url,
    )

    _slack(
        f":x: *Task failed* `{ti.dag_id}.{ti.task_id}`\n"
        f">Run: `{ti.run_id}` · Tries: {ti.try_number}/{ti.max_tries + 1}\n"
        f">Error: `{str(exception)[:300]}`\n"
        f">Logs: {log_url}"
    )
