"""
tests/test_new_features.py
--------------------------
Tests for: callbacks, failure injection hook, data generator, rerun script.
Run with:  pytest tests/ -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_context(xcom_store=None, try_number=1, conf=None):
    store = xcom_store or {}
    ti = MagicMock()
    ti.try_number = try_number
    ti.max_tries = 3
    ti.dag_id = "ml_training_pipeline"
    ti.task_id = "data_validation"
    ti.run_id = "test_run_001"
    ti.log_url = "http://localhost:8080/log"
    ti.xcom_pull.side_effect = lambda task_ids, key: store.get((task_ids, key))
    ti.xcom_push.side_effect = lambda key, value: store.update({("self", key): value})

    dag_run = MagicMock()
    dag_run.conf = conf or {}

    return {"ti": ti, "dag_run": dag_run, "exception": None}


# ── Callbacks ──────────────────────────────────────────────────────────────────

def test_on_task_retry_no_slack(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    from tasks.callbacks import on_task_retry
    ctx = make_context()
    ctx["exception"] = RuntimeError("GPU OOM")
    on_task_retry(ctx)   # should not raise


def test_on_task_failure_no_slack(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    from tasks.callbacks import on_task_failure
    ctx = make_context()
    ctx["exception"] = ValueError("Disk full")
    on_task_failure(ctx)  # should not raise


def test_on_task_retry_calls_slack(monkeypatch):
    calls = []
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "http://fake-webhook")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=10: calls.append(req))

    from tasks import callbacks
    import importlib
    importlib.reload(callbacks)

    ctx = make_context()
    ctx["exception"] = RuntimeError("timeout")
    callbacks.on_task_retry(ctx)
    assert len(calls) == 1


# ── Failure injection hook ─────────────────────────────────────────────────────

def test_injection_hook_raises_on_early_attempt():
    """Hook should raise when try_number < inject_failure_on_validation."""
    from tasks.data_validation import _check_injection
    ctx = make_context(try_number=1, conf={"inject_failure_on_validation": 2})
    with pytest.raises(RuntimeError, match="INJECTED FAILURE"):
        _check_injection(ctx)


def test_injection_hook_passes_on_later_attempt():
    """Hook should not raise when try_number >= inject_failure_on_validation."""
    from tasks.data_validation import _check_injection
    ctx = make_context(try_number=2, conf={"inject_failure_on_validation": 2})
    _check_injection(ctx)   # should not raise


def test_injection_hook_no_op_when_zero():
    """Hook should do nothing when flag is 0 (normal run)."""
    from tasks.data_validation import _check_injection
    ctx = make_context(try_number=1, conf={"inject_failure_on_validation": 0})
    _check_injection(ctx)   # should not raise


def test_injection_hook_no_op_when_missing():
    """Hook should do nothing when conf key is absent."""
    from tasks.data_validation import _check_injection
    ctx = make_context(try_number=1, conf={})
    _check_injection(ctx)   # should not raise


# ── Data generator ─────────────────────────────────────────────────────────────

def test_generate_returns_correct_shape():
    from scripts.generate_data import generate
    df = generate(n_rows=1000, seed=42)
    assert len(df) == 1000
    assert "target" in df.columns
    assert "id" in df.columns
    assert df["target"].isin([0, 1]).all()


def test_generate_has_expected_columns():
    from scripts.generate_data import generate
    df = generate(n_rows=500, seed=7)
    required = {"id", "feature_a", "feature_b", "feature_c", "target"}
    assert required.issubset(set(df.columns))


def test_generate_has_nulls():
    from scripts.generate_data import generate
    df = generate(n_rows=5000, seed=42)
    # At least one of feature_a, feature_b, feature_d should have nulls
    has_nulls = df[["feature_a", "feature_b", "feature_d"]].isnull().any().any()
    assert has_nulls, "Expected some null values in generated data"


def test_generate_class_balance():
    from scripts.generate_data import generate
    df = generate(n_rows=10_000, seed=42)
    balance = df["target"].value_counts(normalize=True)
    # Both classes should be present and minority class > 10%
    assert len(balance) == 2
    assert balance.min() > 0.10


def test_generate_saves_parquet(tmp_path):
    from scripts.generate_data import generate
    df = generate(n_rows=200, seed=1)
    out = tmp_path / "test.parquet"
    df.to_parquet(out, index=False)
    loaded = pd.read_parquet(out)
    assert len(loaded) == 200


# ── Rerun script (unit-level, no Airflow needed) ──────────────────────────────

def test_get_downstream_tasks_from_training():
    from scripts.rerun_from_task import get_downstream_tasks
    downstream = get_downstream_tasks("model_training")
    assert downstream[0] == "model_training"
    assert "model_evaluation" in downstream
    assert "model_registry" in downstream
    assert "data_ingestion" not in downstream


def test_get_downstream_tasks_from_start():
    from scripts.rerun_from_task import get_downstream_tasks
    downstream = get_downstream_tasks("data_ingestion")
    assert downstream[0] == "data_ingestion"
    assert "pipeline_complete" in downstream


def test_get_downstream_tasks_unknown_raises():
    from scripts.rerun_from_task import get_downstream_tasks
    with pytest.raises(SystemExit):
        get_downstream_tasks("nonexistent_task")
