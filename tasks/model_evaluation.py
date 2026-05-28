"""
tasks/model_evaluation.py
-------------------------
Evaluate on held-out test set, log test metrics to MLflow.
check_threshold() is a BranchPythonOperator — it returns the task_id to run next.
"""
import logging
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib

log = logging.getLogger(__name__)

_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)


def evaluate_model(execution_date: str, threshold: float = 0.80, **context) -> dict:
    ti = context["ti"]
    train_result = ti.xcom_pull(task_ids="model_training", key="return_value")
    pre          = ti.xcom_pull(task_ids="data_preprocessing", key="preprocessing_result")
    feat         = ti.xcom_pull(task_ids="feature_engineering", key="feature_result")

    df = pd.read_parquet(pre["preprocessed_path"])
    df = df.fillna(0)

    X = df.drop(columns=["id", "target"], errors="ignore")
    X = X.select_dtypes(exclude=["object"])
    y = df["target"]

    # Held-out test split (same seed → reproducible)
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=CFG["data"]["test_split"],
        random_state=CFG["data"]["random_state"],
        stratify=y,
    )

    # Load model from MLflow
    mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])

    model_path = Path(train_result["model_save_path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. "
            "Training must persist the staged model before evaluation runs."
        )

    model = joblib.load(model_path)

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    f1       = float(f1_score(y_test, y_pred, average="weighted"))
    auc      = float(roc_auc_score(y_test, y_pred_prob))
    threshold = float(threshold)

    # Log test metrics back into the same MLflow run
    with mlflow.start_run(run_id=train_result["run_id"]):
        mlflow.log_metrics({
            "test_accuracy": accuracy,
            "test_f1":       f1,
            "test_auc":      auc,
        })

    passed = accuracy >= threshold
    log.info(
        "Evaluation — accuracy=%.4f  f1=%.4f  auc=%.4f  threshold=%.2f  passed=%s",
        accuracy, f1, auc, threshold, passed,
    )

    result = {
        "accuracy":  accuracy,
        "f1":        f1,
        "auc":       auc,
        "threshold": threshold,
        "passed":    passed,
        "run_id":    train_result["run_id"],
    }
    ti.xcom_push(key="evaluation_result", value=result)
    return result


def check_threshold(execution_date: str, threshold: float = 0.80, **context) -> str:
    """
    BranchPythonOperator — returns the task_id of the next task to execute.
    Airflow skips all other branches automatically.
    """
    ti = context["ti"]
    result = ti.xcom_pull(task_ids="model_evaluation", key="evaluation_result")

    if result["passed"]:
        log.info("Accuracy %.4f ≥ threshold %.2f → registering model", result["accuracy"], float(threshold))
        return "model_registry"
    else:
        log.warning("Accuracy %.4f < threshold %.2f → skipping registry", result["accuracy"], float(threshold))
        return "notify_below_threshold"
