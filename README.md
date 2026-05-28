# Automated ML Training Pipeline — Apache Airflow + MLflow

End-to-end automated ML training system using Apache Airflow for orchestration and MLflow for experiment tracking.

## Architecture

```
ml_environment_setup DAG (run once)
  check_nvidia → check_conda → setup_conda_env → verify_env → trigger_training_pipeline
                                                                        │
                                                                        ▼
ml_training_pipeline DAG (daily + event-triggered)

  data_ingestion
        │
  data_validation          ← retry on failure, downstream blocked if fails
        │
   ┌────┴────┐
   │         │             ← parallel
 preproc  features
   │         │
   └────┬────┘
  model_training           ← runs in GPU-enabled conda env if available
        │
  model_evaluation
        │
  check_threshold ──→ notify_below_threshold
        │                        │
  model_registry                 │
        │                        │
        └──→ notify_completion ←─┘
                   │
          pipeline_complete


ml_pipeline_file_sensor_trigger DAG (event-triggered)
  wait_for_new_data_file → move_file_to_raw → trigger_ml_training_pipeline
```

---

## Prerequisites

### 1. Install Docker Desktop
Download from https://www.docker.com/products/docker-desktop
Make sure it is running before proceeding.

### 2. GPU support (optional but recommended)

GPU requires WSL2 on Windows. Skip this section if running CPU-only.

**Install WSL2** (PowerShell as Administrator):
```powershell
wsl --install
# Restart when prompted
```

**Install NVIDIA drivers on Windows** (not inside WSL2):
Download from https://www.nvidia.com/drivers
WSL2 shares the Windows driver automatically — no separate Linux driver needed.

**Install NVIDIA Container Toolkit inside WSL2:**
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**Verify GPU is accessible in Docker:**
```bash
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu22.04 nvidia-smi
```
You should see your GPU listed. If not, check Docker Desktop → Settings → General → Use WSL2 based engine.

### 3. Install Miniconda (required for GPU conda env setup)
```bash
# Inside WSL2 or Linux
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```

---

## Quick start

```bash
# 1. Copy this project
cd ml_pipeline

# 2. Start all services (first boot takes 5-10 min — building custom image)
docker compose up -d

# 3. Wait until healthy
docker compose ps
# All services should show healthy or running

# 4. Open UIs
#    Airflow  → http://localhost:8080  (admin / admin)
#    MLflow   → http://localhost:5000

# 5. Run environment setup DAG first (checks GPU, creates conda env)
#    Airflow UI → ml_environment_setup → ▶ Trigger DAG
#    This triggers ml_training_pipeline automatically when done.

# 6. Or trigger training pipeline directly (uses CPU if setup DAG not run)
#    Airflow UI → ml_training_pipeline → ▶ Trigger DAG
```

**Run unit tests (no Docker needed):**
```bash
pip install pytest scikit-learn xgboost lightgbm pandas numpy mlflow pyyaml joblib pyarrow requests
pytest tests/ -v
# Expected: 26 passed
```

---

## Project structure

```
project_root/
├── dags/
│   ├── ml_training_pipeline.py      # main training DAG
│   ├── ml_setup_dag.py              # GPU + conda environment setup DAG
│   └── ml_pipeline_event_trigger.py # FileSensor + Dataset event trigger DAGs
├── tasks/
│   ├── data_ingestion.py            # L1 — load raw data or generate synthetic
│   ├── data_validation.py           # L2 — schema, null rate, injection hook
│   ├── preprocessing.py             # L3a — impute, encode, scale
│   ├── feature_engineering.py       # L3b — derived features (parallel)
│   ├── model_training.py            # L4 — train + log to MLflow
│   ├── model_evaluation.py          # L5 — test metrics + threshold branch
│   ├── model_registry.py            # L6a — promote to MLflow Staging
│   ├── notifications.py             # L6b — Slack alerts
│   └── callbacks.py                 # on_retry + on_failure callbacks
├── scripts/
│   ├── generate_data.py             # generate sample dataset
│   ├── status_monitor.py            # live DAG status via REST API
│   ├── rerun_from_task.py           # rerun pipeline from any task
│   └── inject_failure.py            # experimental proof of retry behaviour
├── config/
│   ├── pipeline_config.yaml         # all tunable settings
│   ├── requirements.txt             # pip dependencies
│   └── init-db.sh                   # creates airflow + mlflow postgres databases
├── tests/
│   ├── test_pipeline.py             # unit tests for all tasks
│   └── test_new_features.py         # unit tests for callbacks, scripts
├── data/
│   ├── raw/                         # drop your dataset here
│   └── inbox/                       # drop files here to trigger FileSensor DAG
├── models/                          # saved model artifacts
├── Dockerfile                       # custom Airflow image with pinned packages
└── docker-compose.yml
```

---

## Configuration

All settings are in `config/pipeline_config.yaml`. Edit this file — no code changes needed for most customisations.

| Key | Default | Description |
|-----|---------|-------------|
| `environment.python_path` | `""` | Path to existing conda env python. Leave blank to use setup DAG. |
| `data.source_path` | `/opt/airflow/data/raw/dataset.parquet` | Input dataset. Leave blank for synthetic data. |
| `data.id_column` | `id` | Name of the ID column in your dataset |
| `data.target_column` | `target` | Name of the target column in your dataset |
| `data.expected_columns` | see config | List of required columns for validation |
| `data.max_null_rate` | `0.05` | Max allowed null rate per column |
| `model.pretrained_model_path` | `""` | Path to existing joblib model. Leave blank to train. |
| `model.type` | `xgboost` | `xgboost` / `lightgbm` / `random_forest` |
| `model.accuracy_threshold` | `0.80` | Minimum accuracy to register model in MLflow |
| `model.cv_folds` | `5` | Cross-validation folds |

Override per-run via Airflow UI → **Trigger DAG w/ config**:
```json
{
  "model_type": "lightgbm",
  "accuracy_threshold": 0.85
}
```

---

## Bring your own data

**Option A — drop a file:**

Place a Parquet file at `data/raw/dataset.parquet`. The pipeline reads it automatically.

Minimum required columns (names configurable in `pipeline_config.yaml`):

| Column | Type | Notes |
|--------|------|-------|
| `id` | int | unique row identifier |
| at least 1 numeric feature | float | |
| at least 1 categorical feature | str | will be one-hot encoded |
| `target` | int | binary label — 0 or 1 |

Update `pipeline_config.yaml` with your actual column names:
```yaml
data:
  id_column: your_id_col
  target_column: your_target_col
  expected_columns:
    - your_id_col
    - your_feature_1
    - your_feature_2
    - your_target_col
```

**Option B — event trigger (drop into inbox):**

```bash
cp your_data.parquet data/inbox/new_data.parquet
```

The FileSensor DAG detects the file, moves it to `data/raw/`, and triggers the training pipeline automatically.

**Option C — generate synthetic data:**

```bash
python scripts/generate_data.py --rows 100000 --seed 42
```

If `source_path` is blank or the file does not exist, the pipeline generates synthetic data automatically.

---

## Bring your own model

**Option A — pretrained model (skip training):**

Set in `pipeline_config.yaml`:
```yaml
model:
  pretrained_model_path: "/opt/airflow/models/my_model.joblib"
```

The pipeline loads your model, skips training and cross-validation, goes straight to evaluation and registry.

**Option B — use your existing conda environment:**

```yaml
environment:
  python_path: "/home/user/miniconda3/envs/my_env/bin/python"
```

**Option C — add a custom model type:**

1. Add hyperparams to `config/pipeline_config.yaml`:
```yaml
model:
  type: my_model
  my_model:
    n_estimators: 200
    max_depth: 8
    random_state: 42
```

2. Add a branch to `_build_model()` in `tasks/model_training.py`:
```python
elif model_type == "my_model":
    from sklearn.ensemble import GradientBoostingClassifier
    p = mcfg["my_model"]
    return GradientBoostingClassifier(
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        random_state=p["random_state"],
    ), p
```

Any sklearn-compatible model works. The rest of the pipeline requires no changes.

---

## GPU support

The pipeline auto-detects GPU. If the setup DAG finds `nvidia-smi`, it installs CUDA packages in the conda env and XGBoost/LightGBM will use `device=cuda` automatically. Falls back to CPU transparently if no GPU is found.

To enable GPU in Docker, add to `airflow-worker` in `docker-compose.yml`:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

See the Prerequisites section for the host setup steps required before this works.

---

## Testing the system

| Test | How |
|------|-----|
| Pipeline runs in correct order | Airflow Graph view — tasks turn green top to bottom |
| No steps skipped | All tasks show `success` in status monitor |
| Task retries on failure | Trigger DAG w/ config `{"inject_failure_on_validation": 2}` — watch retry count increment |
| Downstream blocked on failure | Trigger DAG w/ config `{"inject_failure_on_validation": 99}` — downstream tasks turn pink |
| Rerun from specific step | `python scripts/rerun_from_task.py --task model_training` |
| DAG status tracking | `python scripts/status_monitor.py --watch` |
| Periodic scheduling | Airflow shows next run at 02:00 UTC |
| Event-based trigger | Drop file into `data/inbox/` — FileSensor fires automatically |
| Results recorded | MLflow UI → Experiments → `ml_training_pipeline` |

Or run all proof tests automatically against a live Airflow instance:
```bash
python scripts/inject_failure.py --test all
```

---

## Utility scripts

```bash
# Generate sample data
python scripts/generate_data.py --rows 100000

# Watch live pipeline status (refreshes every 10s)
python scripts/status_monitor.py --watch

# Show last 5 run history
python scripts/status_monitor.py --history 5

# Rerun from a specific task
python scripts/rerun_from_task.py --task model_training

# List all valid task IDs
python scripts/rerun_from_task.py --list-tasks

# Dry-run (show what would be cleared without doing it)
python scripts/rerun_from_task.py --task model_training --dry-run
```

---

## Slack notifications

```bash
# Set in Airflow UI → Admin → Variables → SLACK_WEBHOOK_URL
# OR in docker-compose.yml environment block:
SLACK_WEBHOOK_URL: https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```

Notifications are sent on:
- Pipeline success (with accuracy, F1, AUC, model version)
- Model below accuracy threshold
- Task failure after all retries exhausted

---

## Retry policy

| Task | Max retries | Retry delay | Notes |
|------|-------------|-------------|-------|
| All tasks | 3 | 5 min exponential | up to 30 min max delay |
| `model_training` | 3 | 2 min | shorter delay covers GPU OOM |

---

## Monitoring

- **Airflow UI** — DAG graph, task logs, run history, XCom values, retry counts
- **MLflow UI** — experiment runs, metrics comparison, model versions, staging status
- **`scripts/status_monitor.py`** — programmatic status table via REST API