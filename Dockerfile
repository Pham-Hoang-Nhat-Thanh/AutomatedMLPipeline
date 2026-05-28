FROM apache/airflow:2.9.1-python3.11

USER root
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

USER airflow
RUN pip install --no-cache-dir \
    scikit-learn \
    xgboost \
    lightgbm \
    mlflow==2.16.2 \
    pandas \
    numpy \
    pyarrow \
    joblib \
    psycopg2-binary \
    pyyaml \
    requests