# Imagen única para producción: Nginx (entrada y login) + MLflow (/) + API (/api/).
# Se construye desde la RAÍZ del proyecto:  docker build -f deploy/Dockerfile -t animal-shelter/app:local .
# Antes hay que tener deploy/snapshot/ (deploy/snapshot.sh) y serving/models/ (serving/export_models.py).
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx openssl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app
WORKDIR /app

COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/main.py .
COPY serving/models /models
# Copia de la base de datos y los artefactos de MLflow (rutas idénticas a las del docker-compose local).
COPY --chown=app:app deploy/snapshot /mlflow/data

COPY deploy/nginx.conf /etc/nginx/nginx.conf
COPY deploy/start.sh /start.sh
RUN chmod +x /start.sh

ENV MODELS_DIR=/models
USER app
EXPOSE 8080
CMD ["/start.sh"]
