"""Definicion de los modelos. Todo el preprocesamiento vive DENTRO del pipeline (sin fuga entre folds)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import semilla, tipos_features

MODELOS = ("dummy", "logistica", "random_forest", "xgboost")


def _preprocesador_logistica(features: list[str]) -> ColumnTransformer:
    tipos = tipos_features()
    categoricas = [f for f in features if tipos[f] == "categorica"]
    resto = [f for f in features if f not in categoricas]
    partes = [("num", Pipeline([("imputar", SimpleImputer(strategy="median", add_indicator=True)),
                                ("escalar", StandardScaler())]), resto)]
    if categoricas:
        # el faltante se trata como una categoria propia (-1)
        partes.append(("cat", Pipeline([("imputar", SimpleImputer(strategy="constant", fill_value=-1)),
                                        ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categoricas))
    return ColumnTransformer(partes)


def crear_modelo(nombre: str, features: list[str], params: dict | None = None, n_jobs: int = -1) -> Pipeline:
    """Crea un pipeline sin ajustar. Los arboles usan su manejo nativo de valores faltantes."""
    params = dict(params or {})
    if nombre == "dummy":
        return Pipeline([("modelo", DummyClassifier(strategy="prior"))])
    if nombre == "logistica":
        return Pipeline([("prep", _preprocesador_logistica(features)),
                         ("modelo", LogisticRegression(C=params.pop("C", 1.0), max_iter=3000))])
    if nombre == "random_forest":
        base = dict(n_estimators=300, min_samples_leaf=20, max_features="sqrt")
        base.update(params)
        return Pipeline([("modelo", RandomForestClassifier(**base, n_jobs=n_jobs, random_state=semilla()))])
    if nombre == "xgboost":
        base = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)
        base.update(params)
        return Pipeline([("modelo", XGBClassifier(**base, objective="binary:logistic", tree_method="hist",
                                                  eval_metric="logloss", n_jobs=n_jobs, random_state=semilla()))])
    raise ValueError(f"Modelo desconocido: {nombre}")
