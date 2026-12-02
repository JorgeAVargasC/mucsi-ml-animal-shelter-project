FROM python:3.12-slim

RUN useradd --create-home --uid 1000 mlflow

RUN pip install --no-cache-dir mlflow==3.18.0

RUN mkdir -p /mlflow/data/artifacts && chown -R mlflow:mlflow /mlflow

USER mlflow
WORKDIR /home/mlflow