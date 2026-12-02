#!/usr/bin/env bash
# Copia la base de datos y los artefactos de tu MLflow local (docker compose) a deploy/snapshot/,
# que es lo que se mete dentro de la imagen. Ejecutar desde la RAÍZ del proyecto, con el servicio mlflow levantado.
set -eu

rm -rf deploy/snapshot
mkdir -p deploy/snapshot

# Copia consistente de SQLite (aunque el servidor esté en uso)
docker compose exec -T mlflow python -c "
import sqlite3
src = sqlite3.connect('/mlflow/data/mlflow.db')
dst = sqlite3.connect('/mlflow/data/snapshot.db')
src.backup(dst)
dst.close()
"
docker compose cp mlflow:/mlflow/data/snapshot.db deploy/snapshot/mlflow.db
docker compose exec -T mlflow rm /mlflow/data/snapshot.db
docker compose cp mlflow:/mlflow/data/artifacts deploy/snapshot/

echo "Snapshot listo en deploy/snapshot:"
du -sh deploy/snapshot deploy/snapshot/*
