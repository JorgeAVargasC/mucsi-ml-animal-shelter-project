"""Descarga a disco los modelos 'champion' del Model Registry, para servirlos sin servidor de tracking.

Deja los modelos en serving/models/classifier y serving/models/regressor. La API los carga desde ahí.

Uso (con el servidor de MLflow levantado, desde la raíz del proyecto):
  python serving/export_models.py
"""
import os
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
OUT = Path(__file__).resolve().parent / "models"
MODELS = {"classifier": "animal-shelter-outcome-classifier",
          "regressor": "animal-shelter-adoption-time-regressor"}


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    for folder, name in MODELS.items():
        version = client.get_model_version_by_alias(name, "champion")
        dst = OUT / folder
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@champion", dst_path=str(dst))
        found = [p.parent.relative_to(dst) for p in dst.rglob("MLmodel")]
        print(f"{name} v{version.version} -> {dst}  (MLmodel en: {found or 'NO ENCONTRADO'})")


if __name__ == "__main__":
    main()
