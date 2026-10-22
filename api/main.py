"""API REST del sistema (FastAPI). No guarda las respuestas de los usuarios: cada consulta se calcula y se descarta.

Uso local:  uvicorn api.main:app --reload        (documentacion interactiva en http://127.0.0.1:8000/docs)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import servicio
from api.esquemas import Entrada, Resultado


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    servicio.predictor()   # el modelo se carga una sola vez al iniciar
    yield


app = FastAPI(title="Estimación de la probabilidad de diabetes declarada",
              description="Modelo XGBoost calibrado y explicable entrenado con BRFSS 2015 y ajustado a BRFSS 2025. "
                          "No es un diagnóstico médico.",
              version="1.0.0", lifespan=ciclo_de_vida)
app.add_middleware(CORSMiddleware,
                   allow_origins=os.environ.get("DIABETES_ORIGENES", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/salud")
def salud() -> dict:
    return {"estado": "ok", "modelo": servicio.ruta_modelo().name}


@app.get("/modelo")
def modelo() -> dict:
    meta, a = servicio.metadatos(), servicio.predictor().a
    return {"version": servicio.ruta_modelo().stem, "decision": meta.get("decision"),
            "algoritmo": "XGBoost con calibración de Platt", "variables": servicio.predictor().variables,
            "n_entrenamiento": meta.get("n_entrenamiento"), "ajuste_intercepto_2025": a.get("ajuste_intercepto", 0.0),
            "corte_bajo": a["umbral_bajo"], "corte_alto": a["umbral_alto"],
            "poblacion_referencia": servicio.POBLACION, "aviso": servicio.AVISO,
            "uso_contraindicado": meta.get("uso_contraindicado")}


@app.post("/prediccion", response_model=Resultado)
def prediccion(entrada: Entrada) -> Resultado:
    return servicio.estimar(entrada)
