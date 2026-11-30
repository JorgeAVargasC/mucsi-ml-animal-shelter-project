#!/usr/bin/env bash
# Arranque del contenedor: login -> MLflow -> API -> Nginx. Si cualquier proceso cae, el contenedor termina.
set -eu

: "${TRACKING_USER:?Falta TRACKING_USER}"
: "${TRACKING_PASSWORD:?Falta TRACKING_PASSWORD}"

# 1. Archivo de contraseñas para Nginx (la contraseña no queda en la imagen ni en la lista de procesos)
mkdir -p /tmp/nginx
printf '%s:%s\n' "$TRACKING_USER" "$(printf '%s' "$TRACKING_PASSWORD" | openssl passwd -apr1 -stdin)" > /tmp/htpasswd

# 2. MLflow, solo en localhost
mlflow server --host 127.0.0.1 --port 5000 \
    --backend-store-uri sqlite:////mlflow/data/mlflow.db \
    --workers 1 \
    --serve-artifacts --artifacts-destination /mlflow/data/artifacts &

# 3. API, solo en localhost, sabiendo que cuelga de /api
python -m uvicorn main:app --app-dir /app --host 127.0.0.1 --port 8000 --root-path /api &

# 4. Esperar a que ambos respondan antes de abrir la puerta pública
wait_for() {
    for _ in $(seq 1 90); do
        python -c "import urllib.request,sys; urllib.request.urlopen('$1', timeout=2)" 2>/dev/null && return 0
        sleep 1
    done
    echo "No respondió a tiempo: $1" >&2
    exit 1
}
wait_for http://127.0.0.1:5000/health
wait_for http://127.0.0.1:8000/health

nginx -e /dev/stderr &

# Si cualquiera de los tres procesos termina, salir (Azure reiniciará el contenedor)
wait -n
exit 1
