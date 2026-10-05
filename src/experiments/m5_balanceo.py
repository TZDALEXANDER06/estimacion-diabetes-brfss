"""M5 — Experimento de balanceo (hipotesis H3).

Mismo modelo (M-risk) en 4 condiciones. El remuestreo ocurre SOLO dentro del fold de entrenamiento
(pipeline de imbalanced-learn). Para comparar en igualdad de condiciones, las 4 condiciones comparten
la misma imputacion previa (mediana), porque SMOTE-NC no acepta valores faltantes.

Uso:  python -m src.experiments.m5_balanceo
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import semilla, tipos_features
from src.data.load import cargar_desarrollo
from src.experiments.comun import mejores_parametros
from src.models.validacion import agregar, validar
from src.utils import cronometro, guardar_tabla

CONDICIONES = ["sin_correccion", "pesos_de_clase", "sobremuestreo_aleatorio", "smote_nc"]


def _clasificador(modelo: str, condicion: str, razon_neg_pos: float):
    if modelo == "logistica":
        peso = "balanced" if condicion == "pesos_de_clase" else None
        return Pipeline([("escalar", StandardScaler()),
                         ("lr", LogisticRegression(C=mejores_parametros("logistica", "M-risk").get("C", 1.0),
                                                   class_weight=peso, max_iter=3000))])
    params = mejores_parametros("xgboost", "M-risk")
    if condicion == "pesos_de_clase":
        params["scale_pos_weight"] = razon_neg_pos
    return XGBClassifier(**params, objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                         n_jobs=-1, random_state=semilla())


def crear(modelo: str, condicion: str, columnas: list[str], razon_neg_pos: float):
    pasos = [("imputar", SimpleImputer(strategy="median"))]
    if condicion == "sobremuestreo_aleatorio":
        pasos.append(("muestreo", RandomOverSampler(random_state=semilla())))
    elif condicion == "smote_nc":
        tipos = tipos_features()
        categoricas = [i for i, c in enumerate(columnas) if tipos[c] in ("binaria", "categorica")]
        pasos.append(("muestreo", SMOTENC(categorical_features=categoricas, random_state=semilla())))
    pasos.append(("modelo", _clasificador(modelo, condicion, razon_neg_pos)))
    return ImbPipeline(pasos)


def main() -> None:
    X, y, _ = cargar_desarrollo("M-risk")
    razon = float((y == 0).sum() / (y == 1).sum())
    por_fold = []
    for modelo in ["logistica", "xgboost"]:
        for condicion in CONDICIONES:
            with cronometro(f"{modelo} {condicion}"):
                res, _ = validar(crear(modelo, condicion, list(X.columns), razon), X, y,
                                 {"modelo": modelo, "condicion": condicion})
            por_fold.append(res)
            print(f"   AP={res.ap.mean():.4f} prob_media={res.prob_media.mean():.3f} "
                  f"intercepto={res.intercepto.mean():.2f} brier={res.brier.mean():.4f}")
    todo = pd.concat(por_fold)
    guardar_tabla(todo, "m5_balanceo_por_fold")
    tabla = agregar(todo, ["modelo", "condicion"])
    tabla["prevalencia_real"] = float(np.mean(y))
    guardar_tabla(tabla, "m5_balanceo")


if __name__ == "__main__":
    main()
