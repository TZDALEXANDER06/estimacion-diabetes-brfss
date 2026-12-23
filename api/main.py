"""API REST del sistema (FastAPI). No guarda las respuestas de los usuarios: cada consulta se calcula y se descarta.

Uso local:  uvicorn api.main:app --reload
  - pagina web:              http://127.0.0.1:8000/
  - documentacion de la API: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api import servicio, servicio18
from api.esquemas import Entrada, Resultado
from api.esquemas18 import Entrada18, Idioma
from src.config import RAIZ

CARPETA_WEB = Path(os.environ.get("DIABETES_WEB", RAIZ / "web" if (RAIZ / "web").is_dir() else RAIZ.parent / "web"))


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    servicio.predictor()   # el modelo se carga una sola vez al iniciar
    if servicio18.ruta_modelo().exists():
        servicio18.predictor()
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
    return {"estado": "ok", "modelo": servicio.ruta_modelo().name, "modelo_v2": servicio18.ruta_modelo().name}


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


# Version 2: modelo de 18 preguntas (decision D14), con textos en espanol o ingles (?idioma=es|en).
# La version 1 se conserva sin cambios: es la que se evaluo en el proyecto de titulacion.
@app.get("/v2/modelo")
def modelo_v2(idioma: Idioma = Idioma.es) -> dict:
    return servicio18.ficha(idioma.value)


@app.post("/v2/prediccion", response_model=Resultado)
def prediccion_v2(entrada: Entrada18, idioma: Idioma = Idioma.es) -> Resultado:
    return servicio18.estimar(entrada, idioma.value)


# La pagina web (landing y calculadora) se sirve desde la misma API. Se monta al final para que las rutas de la API
# tengan prioridad; si la carpeta no existe, la API funciona igual.
if CARPETA_WEB.is_dir():
    app.mount("/", StaticFiles(directory=CARPETA_WEB, html=True), name="web")
