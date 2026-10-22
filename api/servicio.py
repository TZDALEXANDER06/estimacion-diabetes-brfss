"""Logica de prediccion: probabilidad calibrada, nivel, intervalo, factores (TreeSHAP) y textos.
Usa el mismo PredictorDiabetes que la evaluacion, para que la API entregue exactamente lo mismo que el pipeline."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import xgboost as xgb

from api import conversion as cv
from api.esquemas import Entrada, Factor, Factores, Intervalo, Resultado
from src.config import ruta
from src.models.predictor import PredictorDiabetes

MODELO_POR_DEFECTO = "modelo_final_100_2025.joblib"   # decision D12
MAX_FACTORES, CONTRIBUCION_MINIMA = 4, 0.05
NUNCA_COMO_PROTECTOR = {"alcohol_elevado"}          # lista blanca de explicabilidad (plan, seccion 10.7)

AVISO = ("Este resultado no es un diagnóstico médico. Estima qué tan parecido es tu perfil al de personas que "
         "declararon un diagnóstico de diabetes en una encuesta de salud de EE. UU. Solo una prueba de glucosa o de "
         "hemoglobina glicosilada (HbA1c) puede confirmar o descartar la diabetes.")
NOTA_FACTORES = ("Cada factor indica cuánto movió tu respuesta el cálculo del modelo comparado con una persona "
                 "promedio de los datos de referencia. Describe cómo calcula el modelo, no las causas de la diabetes.")
POBLACION = ("Adultos de Estados Unidos encuestados por el BRFSS (CDC); probabilidades ajustadas a la encuesta 2025.")
TEXTOS = {
    "bajo": ("Nivel bajo",
             "Tu perfil se parece poco al de las personas con diagnóstico de diabetes. Esto no descarta la "
             "enfermedad: si tienes síntomas o factores de riesgo, consulta con un profesional de salud."),
    "no_concluyente": ("Resultado no concluyente",
                       "Con tus respuestas, el modelo no puede orientar con claridad en ninguna dirección. Conversar "
                       "con un profesional de salud sobre una prueba de glucosa puede ser útil."),
    "elevado": ("Nivel elevado",
                "Tu perfil se parece al de personas con diagnóstico de diabetes. Te recomendamos consultar con un "
                "profesional de salud y realizarte una prueba de glucosa o de hemoglobina glicosilada (HbA1c)."),
}


def ruta_modelo() -> Path:
    return Path(os.environ.get("DIABETES_MODELO", ruta("artefactos") / MODELO_POR_DEFECTO))


@lru_cache
def predictor() -> PredictorDiabetes:
    return PredictorDiabetes.cargar(ruta_modelo())


@lru_cache
def metadatos() -> dict:
    meta = ruta_modelo().with_suffix(".json")
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


def frecuencia_natural(p: float) -> str:
    n = round(p * 100)
    cuantos = "menos de 1" if n < 1 else f"alrededor de {n}"
    return (f"De cada 100 personas con un perfil similar en los datos de referencia, {cuantos} "
            f"{'tenía' if n == 1 else 'tenían'} un diagnóstico de diabetes.")


def contribuciones(X) -> np.ndarray:
    """TreeSHAP exacto de XGBoost (escala logit del modelo antes de calibrar). La ultima columna es el valor base."""
    booster = predictor().a["modelo"].named_steps["modelo"].get_booster()
    return booster.predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)[0]


def factores(X, e: Entrada) -> Factores:
    phi = contribuciones(X)[:-1]
    legibles = cv.respuestas_legibles(e)
    aumentan, disminuyen = [], []
    for var, c in sorted(zip(X.columns, phi), key=lambda z: -abs(z[1])):
        if math.isnan(X.iloc[0][var]) or abs(c) < CONTRIBUCION_MINIMA:
            continue                                  # respuestas "no sé" o aportes despreciables no se explican
        f = Factor(variable=var, etiqueta=cv.ETIQUETAS[var], respuesta=legibles[var], contribucion=round(float(c), 4))
        if c > 0 and len(aumentan) < MAX_FACTORES:
            aumentan.append(f)
        elif c < 0 and var not in NUNCA_COMO_PROTECTOR and len(disminuyen) < MAX_FACTORES:
            disminuyen.append(f)
    return Factores(aumentan=aumentan, disminuyen=disminuyen, nota=NOTA_FACTORES)


def advertencias(e: Entrada) -> list[str]:
    avisos = []
    valor = cv.imc(e)
    lo, hi = cv.IMC_HABITUAL
    if not lo <= valor <= hi:
        avisos.append(f"Tu índice de masa corporal ({valor:.1f}) está fuera del rango habitual de los datos con "
                      f"que se entrenó el modelo ({lo:.0f} a {hi:.0f}); el resultado puede ser menos preciso."
                      .replace(".", ",", 1))
    no_se = sum(getattr(e, k).value in ("no_se",) for k in ("hipertension", "colesterol_alto", "acv", "cardiopatia"))
    if no_se:
        avisos.append(f"Respondiste “No sé” en {no_se} pregunta{'s' if no_se > 1 else ''}; el modelo puede "
                      "calcular igual, pero el resultado es menos preciso.")
    return avisos


def estimar(e: Entrada) -> Resultado:
    pred = predictor()
    X = cv.a_dataframe(e, pred.variables)
    r = pred.predecir(X).iloc[0]
    p, nivel = float(r["probabilidad"]), str(r["nivel"])
    titulo, mensaje = TEXTOS[nivel]
    return Resultado(
        nivel=nivel, titulo=titulo, probabilidad=round(p, 4), porcentaje=round(p * 100),
        # rango que cubre Platt y el intervalo Venn-Abers, para que siempre contenga la probabilidad mostrada
        intervalo=Intervalo(inferior=round(min(p, float(r["p_inferior"])), 4),
                            superior=round(max(p, float(r["p_superior"])), 4)),
        frecuencia_natural=frecuencia_natural(p), mensaje=mensaje, imc=round(cv.imc(e), 1),
        factores=factores(X, e), advertencias=advertencias(e), aviso=AVISO, poblacion_referencia=POBLACION)
