# Guía de despliegue

Cómo publicar los resultados del proyecto (MLflow + API de predicción) en una sola URL, a coste 0 €.
Es un extra del proyecto: nada de esto es necesario para reproducir los experimentos.

## Qué se despliega

Una única imagen Docker que contiene tres cosas, detrás de un login compartido:

| Ruta | Qué es |
|---|---|
| `/` | MLflow: experimentos, métricas y Model Registry (solo lectura) |
| `/api/docs` | Swagger de la API de predicción |
| `/healthz` | Comprobación de vida, sin login |

La imagen lleva dentro una **foto** de tu MLflow local (base SQLite y artefactos) y los dos modelos ganadores.
Si cambian los resultados, hay que rehacer la foto y reconstruir la imagen.

## Archivos implicados

| Archivo | Para qué |
|---|---|
| `serving/export_models.py` | Descarga los modelos `champion` del Registry a `serving/models/` |
| `deploy/snapshot.sh` | Copia la base de datos y los artefactos de tu MLflow local a `deploy/snapshot/` |
| `deploy/Dockerfile` | Imagen unificada: Nginx + MLflow + API |
| `deploy/nginx.conf` | Rutas y login (usuario y contraseña compartidos) |
| `deploy/start.sh` | Arranque del contenedor: crea el login, lanza MLflow y la API, y por último Nginx |

`deploy/snapshot/` y `serving/models/` no se suben a Git. Se regeneran con los pasos de abajo.

## 1. Preparar lo que entra en la imagen

Con tu MLflow local levantado (`docker compose up -d`) y desde la raíz del proyecto:

```bash
python serving/export_models.py     # descarga los modelos champion a serving/models/
bash deploy/snapshot.sh             # copia la base de datos y los artefactos a deploy/snapshot/
```

## 2. Construir la imagen

```bash
docker build --platform linux/amd64 -f deploy/Dockerfile -t animal-shelter/app:local .
```

`--platform linux/amd64` es necesario si construyes en un Mac con chip Apple: Azure ejecuta amd64.
La construcción es más lenta con ese flag y la imagen pesa unos 4 GB.

## 3. Probarla en local antes de publicar

```bash
docker run --rm --name shelter-app -p 127.0.0.1:8080:8080 \
  -e TRACKING_USER=demo -e TRACKING_PASSWORD=demo-pass \
  animal-shelter/app:local
```

Comprueba en el navegador (usuario `demo`, contraseña `demo-pass`):

- http://localhost:8080/ muestra los experimentos y los dos modelos registrados.
- http://localhost:8080/api/docs permite ejecutar `POST /predict/animal`.
- Sin credenciales, `/` devuelve 401.

Necesita unos 4.5 GB libres de memoria en Docker. Para la prueba, para tus otros contenedores.

## 4. Publicar la imagen en GHCR

La contraseña **no va en la imagen**. Esta es pública y solo contiene resultados y modelos.

```bash
echo <TOKEN_GITHUB> | docker login ghcr.io -u <usuario> --password-stdin   # token con permiso write:packages
docker tag animal-shelter/app:local ghcr.io/<usuario>/animal-shelter-app:1
docker push ghcr.io/<usuario>/animal-shelter-app:1
```

Después, en GitHub (Packages → el paquete → Package settings), cambia la visibilidad a **Public**.
Así Azure la descarga sin credenciales.

## 5. Crear la app en Azure Container Apps

Los comandos son orientativos; verifica nombres y opciones en la documentación de `az containerapp`.

```bash
az login
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights

az group create -n rg-animal-shelter -l westeurope
az containerapp env create -n env-animal-shelter -g rg-animal-shelter -l westeurope

az containerapp create -n animal-shelter -g rg-animal-shelter \
  --environment env-animal-shelter \
  --image ghcr.io/<usuario>/animal-shelter-app:1 \
  --target-port 8080 --ingress external \
  --min-replicas 0 --max-replicas 1 \
  --cpu 2.5 --memory 5.0Gi \
  --secrets tracking-password=<CONTRASEÑA> \
  --env-vars TRACKING_USER=<USUARIO> TRACKING_PASSWORD=secretref:tracking-password
```

Puntos clave:

- **Mínimo 0 réplicas, máximo 1**: el contenedor se apaga solo cuando nadie lo usa y no consume cupo.
- **Memoria**: la app usa unos 4.4 GiB, por eso se reserva 5 GiB. Con menos, el contenedor se muere por falta de memoria.
- **Credenciales**: se pasan solo como variables de entorno al crear la app. Compártelas con tu equipo y tu docente por un canal privado.
- Al terminar, el comando muestra la URL pública de la app.

## 6. Comprobar y controlar el coste

- Entra en la URL (el primer acceso tarda un par de minutos por el arranque en frío).
- Pasados unos 5 minutos sin uso, comprueba en el portal que la réplica baja a **0**.
- Crea una **alerta de presupuesto** en Cost Management para que Azure avise antes de gastar nada.
- Revisa en la página de precios de Container Apps el cupo gratuito mensual (de memoria: unos 180.000 vCPU-s, 360.000 GiB-s y 2 millones de peticiones). Con esta imagen equivale a unas 20 horas de uso activo al mes.
- No pongas la URL en monitores de disponibilidad ni en scripts que la consulten de forma periódica: mantendrían el contenedor encendido y consumirían el cupo.

## Actualizar los resultados

1. Repite los pasos 1 y 2 (modelos, foto y construcción).
2. Publica con una etiqueta nueva (por ejemplo `:2`), como en el paso 4.
3. Actualiza la app para que use la imagen nueva:

```bash
az containerapp update -n animal-shelter -g rg-animal-shelter \
  --image ghcr.io/<usuario>/animal-shelter-app:2
```

## Limitaciones conocidas

- Es de solo lectura: cualquier cosa que alguien registre en esa instancia se pierde al reiniciarse el contenedor.
- La API de MLflow para clientes (`/api/2.0/...`) choca con el prefijo `/api/` de la API de predicción. La interfaz web de MLflow funciona con normalidad, pero no apuntes `MLFLOW_TRACKING_URI` a esta URL para registrar runs.
- Los modelos se guardaron con Python 3.15 y la imagen usa 3.12. Cargan y predicen bien, pero MLflow muestra un aviso en los logs.
- El regresor solo es válido para animales adoptados; la API lo indica en cada respuesta.
