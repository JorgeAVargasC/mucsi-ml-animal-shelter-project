# Ficha del modelo: Austin Animal Center

Modelos: `results/models/model_clf.joblib` y `model_reg.joblib` (random forest, experimento 1; incluyen el preprocesador).
Datos: `aac_intakes_outcomes.csv`, SHA-256 `1810fc9a…dcdab`. Semilla 42 (`notebooks/config.py`).
Responsables: Katherine Lorenzo, Mauro Cornejo y Jorge Vargas (MUCSI, Universidad de Deusto).

## Uso y evaluación

Uso: apoyo al personal en el ingreso. Ordena la atención; no decide.
- Clasificación: salida probable (Adoption, Transfer, Return to Owner, Euthanasia, Other).
- Regresión: días hasta la adopción, si se adopta.

Fuera de alcance: decidir una eutanasia, usar la probabilidad de `Other` y tomar los días como fecha exacta.
Entrada: especie, tipo y condición de ingreso, sexo, edad en días, raza, color, lugar de hallazgo, fecha y hora, ingresos previos. Solo datos conocidos al ingreso.
Evaluación: 63 681 ingresos de desarrollo y 15 946 de test, separados por animal; validación cruzada agrupada de 5 pliegues.

| Métrica (test) | Modelo | Línea base | Validación cruzada |
|---|---|---|---|
| macro-F1 | 0,578 | 0,118 | 0,576 |
| R² (log) | 0,412 | −0,051 | 0,413 |
| MAE (días) | 18,39 | 24,13 | 18,56 |

F1 por clase: Adoption 0,72; Euthanasia 0,71; Return to Owner 0,64; Transfer 0,62; Other 0,20 (n=218).

## Limitaciones

- Datos de 2013 a 2018 y partición no temporal: el rendimiento puede caer con datos recientes.
- `Other` casi no se detecta (recall 0,13); `Transfer` se confunde con adopción.
- Faltan comportamiento, salud detallada y ocupación del refugio.
- Búsqueda de hiperparámetros con 20 pruebas y el 20 % de los animales.
- Riesgo de profecía autocumplida: usar la predicción para dar más atención a los casos difíciles, no menos.

## Vigilancia y respuesta

Mensual: distribución de especie, tipo de ingreso y edad frente a desarrollo; con salidas reales, macro-F1, F1 por clase y MAE.
- macro-F1 baja más de 0,03 de forma sostenida o cambian las entradas: reentrenar (notebooks 01–05) con test más reciente que desarrollo.
- Muchas razas o ciudades nuevas (van a `infrequent`): reentrenar.

## Reproducibilidad

Orden: notebooks 01, 02, 03 y 05 (los 04 son experimentales; sus parámetros están en `best_params/`).
Cada JSON de parámetros guarda las variables y la huella de los datos; si no coinciden, la carga falla.
Resultados: `results/cross-validation-results.md` y `results/test-final-results.md`.
