"""
tasks/model_registry.py
-----------------------
Transition the MLflow model version to Staging and tag it.
"""
import logging
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

log = logging.getLogger(__name__)

_cfg_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)


def register_model(execution_date: str, **context) -> dict:
    ti = context["ti"]
    eval_result  = ti.xcom_pull(task_ids="model_evaluation", key="evaluation_result")
    train_result = ti.xcom_pull(task_ids="model_training",   key="return_value")

    mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])
    client = MlflowClient()
    model_name = CFG["mlflow"]["registered_model_name"]

    # Register the model directly from the MLflow run artifacts
    model_uri = f"runs:/{train_result['run_id']}/model"

    try:
        registered = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
        )
        version_number = registered.version
    except Exception as e:
        # If no artifact exists in the run, create a new registered model version
        # by logging the model now from the staging directory
        import joblib
        from pathlib import Path

        staging_model = Path(CFG["data"]["staging_dir"]) / execution_date / "model.joblib"
        if not staging_model.exists():
            raise RuntimeError(
                f"No model artifact found in MLflow run {train_result['run_id']} "
                f"and no staging model at {staging_model}. "
                "Check model_training logs."
            ) from e

        with mlflow.start_run(run_id=train_result["run_id"]):
            mlflow.sklearn.log_model(
                joblib.load(staging_model),
                artifact_path="model",
                registered_model_name=model_name,
            )

        versions = client.search_model_versions(f"name='{model_name}'")
        our_version = next(
            (v for v in versions if v.run_id == train_result["run_id"]), None
        )
        version_number = our_version.version if our_version else "unknown"

    # Tag with metadata
    try:
        client.set_model_version_tag(model_name, version_number, "execution_date", execution_date)
        client.set_model_version_tag(model_name, version_number, "accuracy", str(eval_result["accuracy"]))
        client.set_model_version_tag(model_name, version_number, "f1",       str(eval_result["f1"]))
        client.set_model_version_tag(model_name, version_number, "auc",      str(eval_result["auc"]))
        client.set_model_version_tag(model_name, version_number, "model_type", train_result["model_type"])

        client.transition_model_version_stage(
            name=model_name,
            version=version_number,
            stage="Staging",
            archive_existing_versions=True,
        )
    except Exception as e:
        log.warning("Could not tag/transition model version: %s", e)

    log.info("Model v%s → Staging. accuracy=%.4f", version_number, eval_result["accuracy"])

    result = {
        "model_name":    model_name,
        "model_version": version_number,
        "stage":         "Staging",
        "run_id":        train_result["run_id"],
    }
    ti.xcom_push(key="registry_result", value=result)
    return result