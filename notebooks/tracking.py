"""Registro en MLflow compartido por los notebooks."""
import os

import mlflow

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")


def setup(experiment):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)


def log_cv_run(*, model, task, config, params, features, metrics, folds=None):
    """Un run de validación cruzada: parámetros, métricas y resultado por fold."""
    with mlflow.start_run(run_name=f"{model}_{task}_{config}"):
        mlflow.set_tags({"model": model, "task": task, "config": config,
                         "stage": "cross-validation"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"features": list(features)}, "features.json")
        if folds is not None:
            for fold, row in folds.iterrows():
                for name, value in row.items():
                    mlflow.log_metric(f"fold_{name}", value, step=int(fold))