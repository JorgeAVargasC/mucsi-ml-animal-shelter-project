"""Registra en MLflow las búsquedas de Optuna que ya se hicieron, sin repetirlas.

Lee los archivos que dejó `tune()` en las carpetas 04-hyperparameter-optimization-experiment-1 y -2:
  best_params/<nombre>.json   mejores ajustes y configuración de la búsqueda
  trials/<nombre>.csv         las pruebas que se hicieron
  figures/<nombre>_*.png      las dos gráficas

Crea un run por búsqueda en el experimento de MLflow "animal-shelter-hyperparameter-search".
Los runs llevan el tag source=backfill: son un registro posterior, no una ejecución nueva.
Si lo ejecutas otra vez, no duplica los runs que ya existen.

Uso (desde la carpeta notebooks/, con el servidor de MLflow levantado):
  python backfill_optuna.py --dry-run    # muestra qué haría, sin crear nada
  python backfill_optuna.py              # registra de verdad
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

import tracking

EXPERIMENT = "animal-shelter-hyperparameter-search"
HERE = Path(__file__).resolve().parent
DEV_FEATURES = HERE.parent / "data" / "processed" / "dev_features.csv"

# prefijo del nombre de archivo -> nombre de modelo (los mismos que usan los runs de validación cruzada)
MODELS = {"tree": "decision_tree", "knn": "knn", "linear": "linear_logistic",
          "nb": "naive_bayes", "rf": "random_forest", "svm": "svm"}
TASKS = {"clf": "classification", "reg": "regression"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_searches():
    """Todas las búsquedas guardadas: (experimento, nombre, carpeta)."""
    found = []
    for exp in (1, 2):
        folder = HERE / f"04-hyperparameter-optimization-experiment-{exp}"
        for json_path in sorted((folder / "best_params").glob("*.json")):
            found.append((exp, json_path.stem, folder))
    return found


def run_name(name, exp):
    return f"{name}_experiment-{exp}"


def already_logged(name):
    """True si ya existe un run con ese nombre en el experimento."""
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return False
    runs = mlflow.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.runName = '{name}'",
                              max_results=1)
    return len(runs) > 0


def log_search(exp, name, folder, current_hash=None):
    prefix, suffix = name.split("_")
    saved = json.loads((folder / "best_params" / f"{name}.json").read_text(encoding="utf-8"))
    trials = pd.read_csv(folder / "trials" / f"{name}.csv")
    config = saved["configuracion"]
    result = saved["resultado_de_la_busqueda"]
    metric_name = "search_macro_f1" if "macro" in result["metrica"].lower() else "search_r2_log"

    with mlflow.start_run(run_name=run_name(name, exp)):
        mlflow.set_tags({
            "source": "backfill",
            "stage": "hyperparameter-search",
            "model": MODELS[prefix],
            "task": TASKS[suffix],
            "config": f"experiment-{exp}",
            "original_date": saved["fecha"],
            "dev_features_sha256": saved["huella_de_dev_features_sha256"],
            # si es "false", la búsqueda se hizo con una versión distinta de dev_features.csv
            "dev_features_matches_current": ("unknown" if current_hash is None
                                             else str(saved["huella_de_dev_features_sha256"] == current_hash).lower()),
        })
        mlflow.log_params(saved["mejores_parametros"])
        mlflow.log_params({"search_n_trials": config["pruebas"], "search_seed": config["semilla"],
                           "search_subsample": config["fraccion_de_animales_usada"]})
        mlflow.log_metric(metric_name, result["valor"])

        # las pruebas como serie: en la interfaz se ve la curva de la búsqueda
        for _, row in trials[trials["estado"] == "completa"].iterrows():
            mlflow.log_metric("trial_value", row["resultado"], step=int(row["prueba"]))
            mlflow.log_metric("trial_duration_s", row["duracion_segundos"], step=int(row["prueba"]))

        mlflow.log_artifact(str(folder / "best_params" / f"{name}.json"), "best_params")
        mlflow.log_artifact(str(folder / "trials" / f"{name}.csv"), "trials")
        for figure in ("historial", "cortes"):
            mlflow.log_artifact(str(folder / "figures" / f"{name}_{figure}.png"), "figures")


def check_hashes(searches):
    """Compara la huella guardada en cada búsqueda con el dev_features.csv actual."""
    if not DEV_FEATURES.exists():
        print(f"AVISO: no existe {DEV_FEATURES}; no se puede comprobar la huella de los datos.\n")
        return []
    current = sha256(DEV_FEATURES)
    bad = []
    for exp, name, folder in searches:
        saved = json.loads((folder / "best_params" / f"{name}.json").read_text(encoding="utf-8"))
        if saved["huella_de_dev_features_sha256"] != current:
            bad.append(f"{name} (experimento {exp})")
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="muestra qué haría, sin crear nada")
    parser.add_argument("--ignore-hash", action="store_true",
                        help="registra aunque dev_features.csv sea distinto al de la búsqueda")
    args = parser.parse_args()

    searches = find_searches()
    print(f"Búsquedas encontradas: {len(searches)}\n")

    bad = check_hashes(searches)
    if bad and not args.ignore_hash:
        print("Estas búsquedas se hicieron con un dev_features.csv distinto al actual:")
        for item in bad:
            print("  -", item)
        print("\nNo se registró nada. Revisa los datos, o usa --ignore-hash si sabes que es correcto.")
        sys.exit(1)

    if not args.dry_run:
        tracking.setup(EXPERIMENT)

    current_hash = sha256(DEV_FEATURES) if DEV_FEATURES.exists() else None
    created = skipped = 0
    for exp, name, folder in searches:
        label = run_name(name, exp)
        if not args.dry_run and already_logged(label):
            print(f"  ya existe, se omite: {label}")
            skipped += 1
            continue
        if args.dry_run:
            print(f"  se crearía: {label}")
        else:
            log_search(exp, name, folder, current_hash)
            print(f"  registrado: {label}")
        created += 1

    verb = "se crearían" if args.dry_run else "creados"
    print(f"\nRuns {verb}: {created} | omitidos por existir: {skipped}")


if __name__ == "__main__":
    main()
