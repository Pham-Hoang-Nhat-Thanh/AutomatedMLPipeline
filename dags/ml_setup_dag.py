"""
dags/ml_setup_dag.py
====================
Runs ONCE before ml_training_pipeline.
Checks for conda, GPU driver, creates ml_gpu env if missing.
ml_training_pipeline depends on this DAG completing successfully.
"""

from __future__ import annotations
from datetime import datetime, timedelta
from airflow import DAG, Dataset
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

CONDA_ENV_NAME = "ml_gpu"
CONDA_ENV_DATASET = Dataset("file:///opt/airflow/data/ml_gpu_env_ready")

DEFAULT_ARGS = {
    "owner": "ml-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="ml_environment_setup",
    default_args=DEFAULT_ARGS,
    description="Check GPU, check conda, create ml_gpu env if missing. Runs before training.",
    schedule="@once",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["ml", "setup"],
) as dag:

    def check_nvidia(**context):
        import subprocess
        ti = context["ti"]
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                gpu_info = result.stdout.strip()
                print(f"GPU found: {gpu_info}")
                ti.xcom_push(key="gpu_available", value=True)
                ti.xcom_push(key="gpu_info", value=gpu_info)
            else:
                print("nvidia-smi failed — CPU only")
                ti.xcom_push(key="gpu_available", value=False)
                ti.xcom_push(key="gpu_info", value="none")
        except Exception as e:
            print(f"nvidia-smi not accessible ({e}) — CPU only")
            ti.xcom_push(key="gpu_available", value=False)
            ti.xcom_push(key="gpu_info", value="none")

    def check_conda(**context):
        import subprocess
        import shutil
        ti = context["ti"]

        conda_path = shutil.which("conda")
        if not conda_path:
            # Try common locations
            import os
            candidates = [
                os.path.expanduser("~/miniconda3/bin/conda"),
                os.path.expanduser("~/anaconda3/bin/conda"),
                "/opt/conda/bin/conda",
            ]
            for path in candidates:
                if os.path.exists(path):
                    conda_path = path
                    break

        if not conda_path:
            raise RuntimeError(
                "conda not found. Install Miniconda before running this pipeline:\n"
                "  WSL2/Linux: wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh "
                "&& bash Miniconda3-latest-Linux-x86_64.sh && source ~/.bashrc\n"
                "  Windows: https://www.anaconda.com/download/success"
            )

        version = subprocess.run(
            [conda_path, "--version"],
            capture_output=True, text=True
        ).stdout.strip()

        print(f"conda found: {version} at {conda_path}")
        ti.xcom_push(key="conda_path", value=conda_path)

    def setup_conda_env(**context):
        import subprocess
        import os
        ti = context["ti"]

        conda_path  = ti.xcom_pull(task_ids="check_conda",  key="conda_path")
        gpu_available = ti.xcom_pull(task_ids="check_nvidia", key="gpu_available")

        # Check if env already exists
        result = subprocess.run(
            [conda_path, "env", "list"],
            capture_output=True, text=True
        )
        env_exists = CONDA_ENV_NAME in result.stdout

        if env_exists:
            print(f"Conda env '{CONDA_ENV_NAME}' already exists — skipping creation")
        else:
            print(f"Creating conda env '{CONDA_ENV_NAME}'...")
            subprocess.run(
                [conda_path, "create", "-n", CONDA_ENV_NAME, "python=3.11", "-y"],
                check=True
            )
            print("Conda env created")

        # Get python path inside the env
        result = subprocess.run(
            [conda_path, "run", "-n", CONDA_ENV_NAME, "which", "python"],
            capture_output=True, text=True
        )
        python_path = result.stdout.strip()
        print(f"Python path: {python_path}")

        # Install/upgrade packages
        print("Installing packages...")
        packages = [
            "scikit-learn", "xgboost", "lightgbm",
            "mlflow==2.16.2", "pandas", "numpy",
            "pyarrow", "joblib", "pyyaml", "requests"
        ]

        if gpu_available:
            print("GPU detected — installing CUDA toolkit...")
            subprocess.run(
                [conda_path, "install", "-n", CONDA_ENV_NAME,
                 "-c", "conda-forge", "cudatoolkit=11.8", "-y"],
                check=True
            )

        subprocess.run(
            [conda_path, "run", "-n", CONDA_ENV_NAME,
             "pip", "install", "--no-cache-dir"] + packages,
            check=True
        )
        print("Packages installed")
        ti.xcom_push(key="python_path", value=python_path)

    def verify_env(**context):
        import subprocess
        ti = context["ti"]

        conda_path    = ti.xcom_pull(task_ids="check_conda",      key="conda_path")
        gpu_available = ti.xcom_pull(task_ids="check_nvidia",      key="gpu_available")
        python_path   = ti.xcom_pull(task_ids="setup_conda_env",   key="python_path")

        result = subprocess.run(
            [conda_path, "run", "-n", CONDA_ENV_NAME, "python", "-c", """
import xgboost as xgb
import lightgbm as lgb
import sklearn, mlflow, subprocess

print(f"  XGBoost  : {xgb.__version__}")
print(f"  LightGBM : {lgb.__version__}")
print(f"  Sklearn  : {sklearn.__version__}")
print(f"  MLflow   : {mlflow.__version__}")

try:
    r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=3)
    if r.returncode == 0:
        import numpy as np
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=500, random_state=42)
        m = xgb.XGBClassifier(device="cuda", n_estimators=5)
        m.fit(X, y)
        print("  GPU test : XGBoost CUDA OK")
    else:
        print("  GPU test : CPU only")
except Exception as e:
    print(f"  GPU test : CPU only ({e})")
"""],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            raise RuntimeError(f"Env verification failed:\n{result.stderr}")

        # Write the ready flag file so ml_training_pipeline knows setup is done
        import os
        flag_path = "/opt/airflow/data/ml_gpu_env_ready"
        os.makedirs(os.path.dirname(flag_path), exist_ok=True)
        with open(flag_path, "w") as f:
            f.write(python_path)
        print(f"Flag written to {flag_path}")
        print(f"Python path: {python_path}")

    t_check_nvidia = PythonOperator(
        task_id="check_nvidia",
        python_callable=check_nvidia,
    )

    t_check_conda = PythonOperator(
        task_id="check_conda",
        python_callable=check_conda,
    )

    t_setup_env = PythonOperator(
        task_id="setup_conda_env",
        python_callable=setup_conda_env,
    )

    t_verify = PythonOperator(
        task_id="verify_env",
        python_callable=verify_env,
    )

    t_trigger_training = TriggerDagRunOperator(
        task_id="trigger_training_pipeline",
        trigger_dag_id="ml_training_pipeline",
        wait_for_completion=False,
    )

    t_check_nvidia >> t_check_conda >> t_setup_env >> t_verify >> t_trigger_training