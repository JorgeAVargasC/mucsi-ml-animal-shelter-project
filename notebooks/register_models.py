"""Registra los dos modelos finales en el Model Registry de MLflow, listos para servir.

Para cada tarea:
  1. Toma el modelo ya entrenado por el notebook 05 (experimento animal-shelter-final). No reentrena
     ni vuelve a evaluar en test.
  2. Lo envuelve con serving_model.py (cálculo de variables + predicción).
  3. Lo registra con un nombre, y le pone el alias "champion".
  4. Lo vuelve a cargar desde el registro y hace una predicción de prueba.

Uso (desde la carpeta notebooks/, con el servidor de MLflow levantado):
  python register_models.py --dry-run
  python register_models.py

Si se ejecuta otra vez, crea una versión nueva y mueve el alias "champion" a ella.
"""
import argparse
import sys
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

import tracking
from features import add_features
from serving_model import INPUT_COLUMNS

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parent / "data" / "processed" / "austin_animal_center_clean.csv"
SOURCE_EXPERIMENT = "animal-shelter-final"
SERVING_EXPERIMENT = "animal-shelter-serving"

MODELS = {
    "classification": {"source_run": "rf_clf_final", "name": "animal-shelter-outcome-classifier"},
    "regression": {"source_run": "rf_reg_final", "name": "animal-shelter-adoption-time-regressor"},
}


def input_example():
    """Dos filas reales de los datos limpios, en el formato de entrada del modelo servible."""
    df = pd.read_csv(CLEAN).head(2)
    prior_stays = add_features(df)["prior_stays"]
    example = df.rename(columns={"age_upon_intake_(days)": "age_upon_intake_days"})
    example = example[[c for c in INPUT_COLUMNS if c != "prior_stays"]].copy()
    example["prior_stays"] = prior_stays.to_numpy()
    return example[INPUT_COLUMNS]


def latest_run(client, experiment_id, run_name):
    runs = client.search_runs([experiment_id],
                              filter_string=f"tags.mlflow.runName = '{run_name}' AND attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"])
    if not runs:
        sys.exit(f"No existe ningún run '{run_name}' terminado correctamente en {SOURCE_EXPERIMENT}. "
                 "Ejecuta antes el notebook 05 (y borra los runs fallidos).")
    if len(runs) > 1:
        print(f"  AVISO: hay {len(runs)} runs '{run_name}'; se usa el más reciente.")
    return runs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="muestra qué haría, sin registrar nada")
    args = parser.parse_args()

    tracking.setup(SERVING_EXPERIMENT)
    client = MlflowClient()
    source = client.get_experiment_by_name(SOURCE_EXPERIMENT)
    if source is None:
        sys.exit(f"No existe el experimento {SOURCE_EXPERIMENT}. Ejecuta antes el notebook 05.")

    example = input_example()
    print("Ejemplo de entrada:\n", example.T.to_string(), "\n")

    for task, cfg in MODELS.items():
        run = latest_run(client, source.experiment_id, cfg["source_run"])
        print(f"{task}: modelo de '{cfg['source_run']}' (run {run.info.run_id[:8]}) -> '{cfg['name']}'")
        if args.dry_run:
            continue

        local_model = mlflow.artifacts.download_artifacts(f"runs:/{run.info.run_id}/model")
        with mlflow.start_run(run_name=f"serving_{task}"):
            mlflow.set_tags({"task": task, "model": "random_forest", "stage": "serving",
                             "source_run_id": run.info.run_id})
            mlflow.pyfunc.log_model(
                name="model",
                python_model=str(HERE / "serving_model.py"),
                model_config={"task": task},
                artifacts={"sklearn_model": local_model},
                code_paths=[str(HERE / "features.py"), str(HERE / "config.py")],
                input_example=example,
                pip_requirements=[f"{p}=={version(p)}" for p in ("mlflow", "scikit-learn", "pandas", "numpy")],
                registered_model_name=cfg["name"],
            )

        latest = max(int(v.version) for v in client.search_model_versions(f"name='{cfg['name']}'"))
        client.set_registered_model_alias(cfg["name"], "champion", str(latest))
        print(f"  registrado: versión {latest}, alias 'champion'")

        loaded = mlflow.pyfunc.load_model(f"models:/{cfg['name']}@champion")
        print("  predicción de prueba:\n", loaded.predict(example).round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
