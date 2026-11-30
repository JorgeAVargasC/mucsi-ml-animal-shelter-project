"""API de inferencia: carga los dos modelos al arrancar y no necesita servidor de tracking.

Los modelos llevan dentro el cálculo de variables, así que la API recibe los datos originales del animal.
Documentación interactiva en /docs.
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
MODELS = {}

ADOPTION_NOTE = ("Días estimados SI el animal es adoptado: el modelo se entrenó solo con animales adoptados, "
                 "por lo que no dice si será adoptado.")
DISCLAIMER = "Demostración académica con datos históricos del Austin Animal Center. No usar para decisiones reales."


def find_model_dir(base):
    """Carpeta que contiene el archivo MLmodel (según la versión de MLflow puede estar en una subcarpeta)."""
    found = sorted(base.rglob("MLmodel"))
    if not found:
        raise FileNotFoundError(f"No hay un modelo de MLflow en {base}")
    return found[0].parent


@asynccontextmanager
async def lifespan(app):
    for key, folder in (("outcome", "classifier"), ("adoption_time", "regressor")):
        MODELS[key] = mlflow.pyfunc.load_model(str(find_model_dir(MODELS_DIR / folder)))
    yield
    MODELS.clear()


app = FastAPI(title="Animal shelter: predicciones", version="1.0", lifespan=lifespan,
              description=DISCLAIMER)


class Animal(BaseModel):
    """Datos del animal al ingresar al refugio."""
    animal_type: str = Field(examples=["Dog"])
    intake_type: str = Field(examples=["Stray"])
    intake_condition: str = Field(examples=["Normal"])
    sex_upon_intake: str = Field(examples=["Spayed Female"])
    age_upon_intake_days: int = Field(ge=0, description="Edad al ingreso, en días enteros.", examples=[2555])
    breed: str = Field(examples=["Border Terrier/Border Collie"])
    color: str = Field(examples=["White/Tan"])
    found_location: str = Field(examples=["Norht Ec in Austin (TX)"])
    intake_datetime: datetime = Field(examples=["2013-10-01T07:51:00"])
    prior_stays: int = Field(ge=0, description="Ingresos anteriores de este animal en el refugio.",
                             examples=[0])


def to_frame(animal):
    row = animal.model_dump()
    row["intake_datetime"] = animal.intake_datetime.strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame([row])


def predict_outcome(frame):
    probabilities = MODELS["outcome"].predict(frame).iloc[0].astype(float)
    return {"prediction": probabilities.idxmax(), "probabilities": probabilities.round(4).to_dict()}


def predict_days(frame):
    days = float(MODELS["adoption_time"].predict(frame)["estimated_days"].iloc[0])
    return {"estimated_days": round(days, 1), "note": ADOPTION_NOTE}


def guarded(function, frame):
    try:
        return function(frame)
    except Exception as error:  # error de inferencia: se devuelve un mensaje claro en lugar de un 500 opaco
        raise HTTPException(status_code=422, detail=f"No se pudo predecir: {error}")


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(MODELS)}


@app.post("/predict/outcome")
def outcome(animal: Animal):
    """Probabilidad de cada salida: Adoption, Transfer, Return to Owner, Euthanasia u Other."""
    return {**guarded(predict_outcome, to_frame(animal)), "disclaimer": DISCLAIMER}


@app.post("/predict/adoption-time")
def adoption_time(animal: Animal):
    """Días estimados hasta la adopción, suponiendo que el animal es adoptado."""
    return {**guarded(predict_days, to_frame(animal)), "disclaimer": DISCLAIMER}


@app.post("/predict/animal")
def both(animal: Animal):
    """Las dos predicciones juntas."""
    frame = to_frame(animal)
    return {"outcome": guarded(predict_outcome, frame),
            "adoption_time": guarded(predict_days, frame),
            "disclaimer": DISCLAIMER}
