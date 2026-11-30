"""Modelo servible de MLflow (pyfunc): recibe los datos originales de un animal y predice.

Envuelve el Pipeline entrenado (preprocesador + Random forest) y le añade el cálculo de variables
`add_features`, para que quien lo use no tenga que repetir esa lógica. No cambia ni reentrena nada.

Entrada (una fila por animal):
  animal_type, intake_type, intake_condition, sex_upon_intake, age_upon_intake_days,
  breed, color, found_location, intake_datetime, prior_stays

  prior_stays: ingresos anteriores del mismo animal. En el entrenamiento se calcula con el historial
  del refugio; para un animal nuevo hay que indicarlo, no se puede deducir de una sola fila.

Salida:
  clasificación -> una columna por clase con su probabilidad
  regresión     -> estimated_days: días estimados hasta la adopción, SI el animal es adoptado
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import set_model

from features import FEATURES, add_features

INPUT_COLUMNS = ["animal_type", "intake_type", "intake_condition", "sex_upon_intake",
                 "age_upon_intake_days", "breed", "color", "found_location", "intake_datetime",
                 "prior_stays"]


class ShelterPredictor(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import mlflow.sklearn
        self.task = context.model_config["task"]
        self.model = mlflow.sklearn.load_model(context.artifacts["sklearn_model"])

    def predict(self, context, model_input, params=None):
        raw = pd.DataFrame(model_input).copy()
        missing = [c for c in INPUT_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"Faltan columnas de entrada: {missing}")

        prior_stays = raw["prior_stays"].astype(int).to_numpy()
        raw["age_upon_intake_(days)"] = raw["age_upon_intake_days"]  # nombre que espera add_features
        raw["animal_id_intake"] = np.arange(len(raw))                # cada fila es un animal distinto
        features = add_features(raw)
        features["prior_stays"] = prior_stays                        # el valor indicado por el usuario
        X = features[FEATURES]

        if self.task == "classification":
            return pd.DataFrame(self.model.predict_proba(X), columns=list(self.model.classes_))
        return pd.DataFrame({"estimated_days": np.expm1(self.model.predict(X))})


set_model(ShelterPredictor())
