"""Logica de prediccion de la version 2 (modelo de 18 preguntas), con textos en espanol e ingles.
Usa el mismo PredictorDiabetes y la misma regla de niveles (D7 + D13) que la version 1."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import xgboost as xgb

from api import conversion18 as cv
from api.esquemas import Factor, Factores, Intervalo, Resultado
from api.esquemas18 import Entrada18
from src.config import ruta
from src.models.predictor import PredictorDiabetes

MODELO_POR_DEFECTO = "modelo_18_preguntas_2025.joblib"   # decision D14
MAX_FACTORES, CONTRIBUCION_MINIMA = 4, 0.05
NUNCA_COMO_PROTECTOR = {"alcohol_semana"}                 # mismo criterio que la v1 para el alcohol

TEXTOS = {
    "es": {
        "niveles": {
            "bajo": ("Nivel bajo",
                     "Tu perfil se parece poco al de las personas con diagnóstico de diabetes. Esto no descarta la "
                     "enfermedad: si tienes síntomas o factores de riesgo, consulta con un profesional de salud."),
            "no_concluyente": ("Nivel medio",
                               "Tu perfil queda en una zona intermedia: el modelo no puede orientar con claridad en "
                               "ninguna dirección. Conversar con un profesional de salud sobre una prueba de glucosa "
                               "puede ser útil."),
            "elevado": ("Nivel alto",
                        "Tu perfil se parece al de personas con diagnóstico de diabetes. Te recomendamos consultar "
                        "con un profesional de salud y realizarte una prueba de glucosa o de hemoglobina glicosilada "
                        "(HbA1c)."),
        },
        "aviso": ("Este resultado no es un diagnóstico médico. Estima qué tan parecido es tu perfil al de personas "
                  "que declararon un diagnóstico de diabetes en una encuesta de salud de EE. UU. Solo una prueba de "
                  "glucosa o de hemoglobina glicosilada (HbA1c) puede confirmar o descartar la diabetes."),
        "nota": ("Cada factor indica cuánto movió tu respuesta el cálculo del modelo comparado con una persona "
                 "promedio de los datos de referencia. Describe cómo calcula el modelo, no las causas de la diabetes."),
        "poblacion": "Adultos de Estados Unidos encuestados por el BRFSS (CDC); probabilidades ajustadas a la encuesta 2025.",
        "imc": "Tu índice de masa corporal ({v}) está fuera del rango habitual de los datos con que se entrenó el "
               "modelo ({lo} a {hi}); el resultado puede ser menos preciso.",
        "no_se": "Respondiste “No sé” en {n} pregunta{s}; el modelo puede calcular igual, pero el resultado es menos preciso.",
    },
    "en": {
        "niveles": {
            "bajo": ("Low level",
                     "Your profile looks little like that of people with a diabetes diagnosis. This does not rule "
                     "out the disease: if you have symptoms or risk factors, talk to a health professional."),
            "no_concluyente": ("Medium level",
                               "Your profile falls in an intermediate zone: the model cannot point clearly in either "
                               "direction. Talking to a health professional about a glucose test may be useful."),
            "elevado": ("High level",
                        "Your profile looks like that of people with a diabetes diagnosis. We recommend that you see "
                        "a health professional and get a glucose or glycated hemoglobin (HbA1c) test."),
        },
        "aviso": ("This result is not a medical diagnosis. It estimates how similar your profile is to that of people "
                  "who reported a diabetes diagnosis in a U.S. health survey. Only a glucose or glycated hemoglobin "
                  "(HbA1c) test can confirm or rule out diabetes."),
        "nota": ("Each factor shows how much your answer moved the model's calculation compared with an average "
                 "person in the reference data. It describes how the model calculates, not the causes of diabetes."),
        "poblacion": "U.S. adults surveyed by the BRFSS (CDC); probabilities adjusted to the 2025 survey.",
        "imc": "Your body mass index ({v}) is outside the usual range of the data used to train the model "
               "({lo} to {hi}); the result may be less accurate.",
        "no_se": "You answered “Don't know” to {n} question{s}; the model can still calculate, but the result is less accurate.",
    },
}


def ruta_modelo() -> Path:
    return Path(os.environ.get("DIABETES_MODELO18", ruta("artefactos") / MODELO_POR_DEFECTO))


@lru_cache
def predictor() -> PredictorDiabetes:
    return PredictorDiabetes.cargar(ruta_modelo())


@lru_cache
def metadatos() -> dict:
    meta = ruta_modelo().with_suffix(".json")
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


def frecuencia_natural(p: float, idioma: str = "es") -> str:
    n = round(p * 100)
    if idioma == "en":
        cuantos = "fewer than 1" if n < 1 else f"about {n}"
        return (f"Out of every 100 people with a similar profile in the reference data, {cuantos} "
                f"{'was' if n == 1 else 'were'} diagnosed with diabetes.")
    cuantos = "menos de 1" if n < 1 else f"alrededor de {n}"
    return (f"De cada 100 personas con un perfil similar en los datos de referencia, {cuantos} "
            f"{'tenía' if n == 1 else 'tenían'} un diagnóstico de diabetes.")


def contribuciones(X) -> dict[str, float]:
    """TreeSHAP exacto de XGBoost (escala logit), sumado por pregunta: las columnas one-hot forman un factor."""
    booster = predictor().a["modelo"].named_steps["modelo"].get_booster()
    phi = booster.predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)[0][:-1]
    por_columna = dict(zip(X.columns, phi))
    return {g: float(sum(por_columna[c] for c in cols)) for g, cols in cv.GRUPOS.items()}


def factores(X, e: Entrada18, idioma: str = "es") -> Factores:
    aporte = contribuciones(X)
    legibles, etiquetas = cv.respuestas_legibles(e, idioma), cv.ETIQUETAS[idioma]
    fila = X.iloc[0]
    aumentan, disminuyen = [], []
    for g, c in sorted(aporte.items(), key=lambda z: -abs(z[1])):
        if all(math.isnan(fila[col]) for col in cv.GRUPOS[g]) or abs(c) < CONTRIBUCION_MINIMA:
            continue
        f = Factor(variable=g, etiqueta=etiquetas[g], respuesta=legibles[g], contribucion=round(c, 4))
        if c > 0 and len(aumentan) < MAX_FACTORES:
            aumentan.append(f)
        elif c < 0 and g not in NUNCA_COMO_PROTECTOR and len(disminuyen) < MAX_FACTORES:
            disminuyen.append(f)
    return Factores(aumentan=aumentan, disminuyen=disminuyen, nota=TEXTOS[idioma]["nota"])


def advertencias(e: Entrada18, idioma: str = "es") -> list[str]:
    t, avisos = TEXTOS[idioma], []
    valor, (lo, hi) = cv.imc(e), cv.IMC_HABITUAL
    if not lo <= valor <= hi:
        v = f"{valor:.1f}".replace(".", "," if idioma == "es" else ".")
        avisos.append(t["imc"].format(v=v, lo=f"{lo:.0f}", hi=f"{hi:.0f}"))
    respuestas = [e.hispano, e.raza, e.presion_alta, e.medicamento_presion, e.colesterol_alto,
                  e.ultima_medicion_colesterol, e.infarto, e.enfermedad_coronaria, e.enfermedad_renal,
                  e.dificultad_caminar, e.vacuna_neumonia]
    n = sum(1 for r in respuestas if r is not None and r.value == "no_se")
    if n:
        avisos.append(t["no_se"].format(n=n, s="s" if n > 1 else ""))
    return avisos


def estimar(e: Entrada18, idioma: str = "es") -> Resultado:
    pred = predictor()
    X = cv.a_dataframe(e, pred.variables)
    r = pred.predecir(X).iloc[0]
    p, nivel = float(r["probabilidad"]), str(r["nivel"])
    titulo, mensaje = TEXTOS[idioma]["niveles"][nivel]
    return Resultado(
        nivel=nivel, titulo=titulo, probabilidad=round(p, 4), porcentaje=round(p * 100),
        intervalo=Intervalo(inferior=round(min(p, float(r["p_inferior"])), 4),
                            superior=round(max(p, float(r["p_superior"])), 4)),
        frecuencia_natural=frecuencia_natural(p, idioma), mensaje=mensaje, imc=round(cv.imc(e), 1),
        factores=factores(X, e, idioma), advertencias=advertencias(e, idioma), aviso=TEXTOS[idioma]["aviso"],
        poblacion_referencia=TEXTOS[idioma]["poblacion"])


def ficha(idioma: str = "es") -> dict:
    meta, a = metadatos(), predictor().a
    return {"version": ruta_modelo().stem, "decision": meta.get("decision"), "preguntas": meta.get("preguntas", 18),
            "algoritmo": "XGBoost + Platt", "variables": list(cv.GRUPOS),
            "n_entrenamiento": meta.get("n_entrenamiento"), "ajuste_intercepto_2025": a.get("ajuste_intercepto", 0.0),
            "corte_bajo": a["umbral_bajo"], "corte_alto": a["umbral_alto"],
            "poblacion_referencia": TEXTOS[idioma]["poblacion"], "aviso": TEXTOS[idioma]["aviso"]}
