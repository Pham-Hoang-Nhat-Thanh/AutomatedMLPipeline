"""
tests/test_pipeline.py
----------------------
Run with:  pytest tests/ -v
"""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Make tasks importable without Airflow installed
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_context(xcom_store: dict | None = None):
    """Return a fake Airflow task instance context."""
    store = xcom_store or {}
    ti = MagicMock()
    ti.try_number = 1
    ti.max_tries = 3
    ti.xcom_pull.side_effect = lambda task_ids, key: store.get((task_ids, key))
    ti.xcom_push.side_effect = lambda key, value: store.update({("self", key): value})
    dag_run = MagicMock()
    dag_run.conf = {}
    return {"ti": ti, "dag_run": dag_run}


def make_raw_df(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id":        range(n),
        "feature_a": rng.normal(0, 1, n),
        "feature_b": rng.uniform(0, 100, n),
        "feature_c": rng.choice(["X", "Y", "Z"], n),
        "feature_d": rng.normal(5, 2, n),
        "feature_e": rng.integers(1, 10, n).astype(float),
        "target":    rng.integers(0, 2, n),
    })


# ── data_ingestion ─────────────────────────────────────────────────────────────

def test_ingest_creates_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_DIR", str(tmp_path))
    monkeypatch.setattr(
        "tasks.data_ingestion.CFG",
        {
            "data": {
                "source_path": str(tmp_path / "nonexistent.parquet"),
                "staging_dir": str(tmp_path),
                "expected_columns": ["id", "feature_a", "feature_b", "feature_c", "target"],
            }
        },
    )
    from tasks.data_ingestion import ingest_data
    ctx = make_context()
    result = ingest_data("2025-01-01", **ctx)

    assert Path(result["raw_path"]).exists()
    df = pd.read_parquet(result["raw_path"])
    assert "target" in df.columns
    assert result["n_rows"] > 0


# ── data_validation ────────────────────────────────────────────────────────────

def test_validation_passes_clean_data(tmp_path, monkeypatch):
    df = make_raw_df()
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    monkeypatch.setattr(
        "tasks.data_validation.CFG",
        {"data": {
            "expected_columns": list(df.columns),
            "max_null_rate": 0.05,
        }},
    )
    store = {("data_ingestion", "ingestion_meta"): {"raw_path": str(raw_path)}}
    from tasks.data_validation import validate_data
    result = validate_data("2025-01-01", **make_context(store))
    assert result["schema_ok"] is True


def test_validation_fails_missing_column(tmp_path, monkeypatch):
    df = make_raw_df().drop(columns=["target"])
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    monkeypatch.setattr(
        "tasks.data_validation.CFG",
        {"data": {
            "expected_columns": ["id", "feature_a", "feature_b", "feature_c", "feature_d", "feature_e", "target"],
            "max_null_rate": 0.05,
        }},
    )
    store = {("data_ingestion", "ingestion_meta"): {"raw_path": str(raw_path)}}
    from tasks.data_validation import validate_data
    with pytest.raises(ValueError, match="Missing columns"):
        validate_data("2025-01-01", **make_context(store))


def test_validation_fails_high_nulls(tmp_path, monkeypatch):
    df = make_raw_df()
    df.loc[:800, "feature_a"] = None           # 80% nulls
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    monkeypatch.setattr(
        "tasks.data_validation.CFG",
        {"data": {"expected_columns": list(df.columns), "max_null_rate": 0.05}},
    )
    store = {("data_ingestion", "ingestion_meta"): {"raw_path": str(raw_path)}}
    from tasks.data_validation import validate_data
    with pytest.raises(ValueError, match="null rate"):
        validate_data("2025-01-01", **make_context(store))


# ── preprocessing ──────────────────────────────────────────────────────────────

def test_preprocessing_no_nulls_after(tmp_path):
    df = make_raw_df()
    df.loc[:50, "feature_a"] = None
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    store = {("data_ingestion", "ingestion_meta"): {"raw_path": str(raw_path)}}
    from tasks.preprocessing import preprocess_data
    result = preprocess_data("2025-01-01", **make_context(store))

    out = pd.read_parquet(result["preprocessed_path"])
    assert out.isnull().sum().sum() == 0


# ── feature_engineering ────────────────────────────────────────────────────────

def test_feature_engineering_adds_columns(tmp_path):
    df = make_raw_df()
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    store = {("data_ingestion", "ingestion_meta"): {"raw_path": str(raw_path)}}
    from tasks.feature_engineering import engineer_features
    result = engineer_features("2025-01-01", **make_context(store))

    out = pd.read_parquet(result["features_path"])
    assert result["n_new_features"] > 0
    assert len(out.columns) > len(df.columns)


# ── model_training ─────────────────────────────────────────────────────────────

def test_model_builder_returns_estimator():
    from tasks.model_training import _build_model
    for mtype in ("xgboost", "lightgbm", "random_forest"):
        model, params = _build_model(mtype)
        assert hasattr(model, "fit")
        assert isinstance(params, dict)


def test_model_builder_raises_on_unknown():
    from tasks.model_training import _build_model
    with pytest.raises(ValueError, match="Unknown model_type"):
        _build_model("banana")


# ── check_threshold ────────────────────────────────────────────────────────────

def test_check_threshold_passes():
    store = {("model_evaluation", "evaluation_result"): {"accuracy": 0.92, "passed": True}}
    from tasks.model_evaluation import check_threshold
    branch = check_threshold("2025-01-01", threshold=0.80, **make_context(store))
    assert branch == "model_registry"


def test_check_threshold_fails():
    store = {("model_evaluation", "evaluation_result"): {"accuracy": 0.72, "passed": False}}
    from tasks.model_evaluation import check_threshold
    branch = check_threshold("2025-01-01", threshold=0.80, **make_context(store))
    assert branch == "notify_below_threshold"


def test_evaluate_model_loads_staged_model(tmp_path, monkeypatch):
    df = make_raw_df()
    preprocessed_path = tmp_path / "preprocessed.parquet"
    df.to_parquet(preprocessed_path)

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"staged-model")

    class StubModel:
        def predict(self, x):
            return np.zeros(len(x), dtype=int)

        def predict_proba(self, x):
            return np.tile(np.array([[0.2, 0.8]]), (len(x), 1))

    expected_model = StubModel()

    store = {
        ("model_training", "return_value"): {
            "run_id": "abc123",
            "model_save_path": str(model_path),
        },
        ("data_preprocessing", "preprocessing_result"): {
            "preprocessed_path": str(preprocessed_path),
        },
        ("feature_engineering", "feature_result"): {},
    }

    from tasks import model_evaluation as mod
    import contextlib

    monkeypatch.setattr(mod.mlflow, "set_tracking_uri", lambda *args, **kwargs: None)
    monkeypatch.setattr(mod.mlflow, "start_run", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(mod.mlflow, "log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(mod.mlflow, "set_experiment", lambda *args, **kwargs: None)

    load_calls = []

    def fake_load(path):
        load_calls.append(Path(path))
        return expected_model

    monkeypatch.setattr(mod.joblib, "load", fake_load)

    result = mod.evaluate_model("2025-01-01", threshold=0.50, **make_context(store))

    assert load_calls == [model_path]
    assert result["passed"] is True


# ── notifications ──────────────────────────────────────────────────────────────

def test_notify_success_no_webhook(monkeypatch):
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    store = {
        ("model_evaluation", "evaluation_result"): {"accuracy": 0.92, "f1": 0.91, "auc": 0.96},
        ("model_training",   "return_value"):   {"model_type": "xgboost", "run_id": "abc123"},
        ("model_registry",   "registry_result"):   {"model_name": "ml_pipeline_model", "model_version": "3"},
    }
    from tasks.notifications import notify_success
    notify_success("2025-01-01", **make_context(store))   # should not raise
