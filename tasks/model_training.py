"""
tasks/model_training.py
-----------------------
Merge preprocessed + engineered features, train with CV, log to MLflow.
Retries are handled by Airflow (max 3, exponential backoff) — covers GPU OOM etc.
"""

def train_model(model_type: str, execution_date: str, preprocessed_path: str) -> dict:
    import logging
    import os
    import yaml
    import pandas as pd
    import joblib
    import mlflow
    from pathlib import Path
    from sklearn.model_selection import StratifiedKFold, cross_validate

    log = logging.getLogger(__name__)

    _cfg_path = Path("/opt/airflow/config/pipeline_config.yaml")
    with open(_cfg_path) as f:
        CFG = yaml.safe_load(f)

    def _build_model(m_type: str):
        """Return (model, params_dict) for MLflow logging."""
        mcfg = CFG["model"]

        if m_type == "xgboost":
            from xgboost import XGBClassifier
            p = mcfg["xgboost"]
            return XGBClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                learning_rate=p["learning_rate"],
                subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"],
                random_state=p["random_state"],
                eval_metric="logloss",
                n_jobs=-1,
            ), p

        elif m_type == "lightgbm":
            from lightgbm import LGBMClassifier
            p = mcfg["lightgbm"]
            return LGBMClassifier(
                n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"],
                num_leaves=p["num_leaves"],
                random_state=p["random_state"],
                n_jobs=-1,
            ), p

        elif m_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            p = mcfg["random_forest"]
            return RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                random_state=p["random_state"],
                n_jobs=-1,
            ), p

        else:
            raise ValueError(
                f"Unknown model_type '{m_type}'. "
                "Choose from: xgboost, lightgbm, random_forest"
            )

    # ── Check for pretrained model ─────────────────────────────────────────────
    pretrained = CFG["model"].get("pretrained_model_path", "").strip()
    if pretrained:
        if not Path(pretrained).exists():
            raise FileNotFoundError(
                f"pretrained_model_path '{pretrained}' set in pipeline_config.yaml does not exist."
            )
        log.info("Loading pretrained model from %s", pretrained)
        model = joblib.load(pretrained)

        mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])
        mlflow.set_experiment(CFG["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name=f"pretrained_{execution_date}") as run:
            mlflow.log_params({
                "model_type":     "pretrained",
                "source":         pretrained,
                "execution_date": execution_date,
            })
            run_id = run.info.run_id

        model_save_path = Path(CFG["data"]["staging_dir"]) / execution_date / "model.joblib"
        model_save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_save_path)
        log.info("Pretrained model saved to staging: %s", model_save_path)

        result = {
            "run_id":           run_id,
            "model_type":       "pretrained",
            "model_save_path":  str(model_save_path),
            "cv_accuracy":      None,
            "cv_f1":            None,
            "cv_auc":           None,
            "n_features":       None,
            "feature_names":    [],
            "execution_date":   execution_date,
        }
        
        return result


    # Use preprocessed data only (already encoded + scaled)
    df = pd.read_parquet(preprocessed_path)
    df = df.fillna(0)

    X = df.drop(columns=["id", "target"], errors="ignore")
    X = X.select_dtypes(exclude=["object"])
    y = df["target"]

    log.info("Training %s on %d rows × %d features", model_type, len(X), X.shape[1])

    # ── Build model ────────────────────────────────────────────────────────────
    model, model_params = _build_model(model_type)

    # ── Cross-validation ───────────────────────────────────────────────────────
    cv = StratifiedKFold(n_splits=CFG["model"]["cv_folds"], shuffle=True, random_state=42)
    cv_scores = cross_validate(
        model, X, y, cv=cv,
        scoring=["accuracy", "f1_weighted", "roc_auc"],
        return_train_score=True,
        n_jobs=-1,
    )

    cv_accuracy = float(cv_scores["test_accuracy"].mean())
    cv_f1       = float(cv_scores["test_f1_weighted"].mean())
    cv_auc      = float(cv_scores["test_roc_auc"].mean())
    log.info("CV done — accuracy=%.4f  f1=%.4f  auc=%.4f", cv_accuracy, cv_f1, cv_auc)

    # ── Final fit on full data ─────────────────────────────────────────────────
    model.fit(X, y)

    # ── Log to MLflow ──────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])
    mlflow.set_experiment(CFG["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=f"{model_type}_{execution_date}") as run:
        mlflow.log_params({
            "model_type":     model_type,
            "execution_date": execution_date,
            "cv_folds":       CFG["model"]["cv_folds"],
            "n_features":     X.shape[1],
            "n_rows":         len(X),
            **model_params,
        })
        mlflow.log_metrics({
            "cv_accuracy": cv_accuracy,
            "cv_f1":       cv_f1,
            "cv_auc":      cv_auc,
        })
        
        # Save model to staging dir for registry task
        model_save_path = Path(CFG["data"]["staging_dir"]) / execution_date / "model.joblib"
        joblib.dump(model, model_save_path)
        log.info("Model saved to %s", model_save_path)
        run_id = run.info.run_id

    log.info("MLflow run logged. run_id=%s", run_id)

    result = {
        "run_id":         run_id,
        "model_type":     model_type,
        "model_save_path": str(model_save_path),
        "cv_accuracy":    cv_accuracy,
        "cv_f1":          cv_f1,
        "cv_auc":         cv_auc,
        "n_features":     X.shape[1],
        "feature_names":  list(X.columns),
        "execution_date": execution_date,
    }
    return result
