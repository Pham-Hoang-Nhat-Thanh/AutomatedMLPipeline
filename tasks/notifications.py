"""
tasks/notifications.py
----------------------
Slack webhook notifications for success and below-threshold runs.
Set the SLACK_WEBHOOK_URL environment variable (Airflow Variable or secret).
"""
import json
import logging
import os
import urllib.request

log = logging.getLogger(__name__)


def _post_slack(message: str) -> None:
    webhook = os.getenv("SLACK_WEBHOOK_URL", "")
    if not webhook:
        log.info("SLACK_WEBHOOK_URL not set — printing notification only:\n%s", message)
        return
    payload = json.dumps({"text": message}).encode()
    req = urllib.request.Request(
        webhook, data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            log.info("Slack notified. status=%d", resp.status)
    except Exception as exc:
        log.warning("Slack notification failed (non-fatal): %s", exc)


def notify_success(execution_date: str, **context) -> None:
    ti = context["ti"]
    eval_r  = ti.xcom_pull(task_ids="model_evaluation", key="evaluation_result") or {}
    train_r = ti.xcom_pull(task_ids="model_training",   key="return_value")   or {}
    reg_r   = ti.xcom_pull(task_ids="model_registry",   key="registry_result")   or {}

    msg = (
        f":white_check_mark: *ML Pipeline — Run complete* `{execution_date}`\n"
        f">Type: `{train_r.get('model_type', '—')}` | "
        f"Accuracy: `{eval_r.get('accuracy', 0):.4f}` | "
        f"F1: `{eval_r.get('f1', 0):.4f}` | "
        f"AUC: `{eval_r.get('auc', 0):.4f}`\n"
        f">MLflow run: `{train_r.get('run_id', '—')}` | "
        f"Registry: `{reg_r.get('model_name', '—')} v{reg_r.get('model_version', '—')}` → Staging"
    )
    log.info("Sending success notification for %s", execution_date)
    _post_slack(msg)


def notify_failure(execution_date: str, **context) -> None:
    ti = context["ti"]
    eval_r = ti.xcom_pull(task_ids="model_evaluation", key="evaluation_result") or {}

    msg = (
        f":x: *ML Pipeline — Below threshold* `{execution_date}`\n"
        f">Accuracy: `{eval_r.get('accuracy', 0):.4f}` < "
        f"threshold: `{eval_r.get('threshold', 0):.2f}` — model NOT registered.\n"
        f">Check training data quality or tune hyperparameters."
    )
    log.warning("Model below threshold on %s", execution_date)
    _post_slack(msg)
