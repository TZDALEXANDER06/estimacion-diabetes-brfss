"""Validacion cruzada estratificada con los MISMOS folds para todos los modelos."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.config import experimento, semilla
from src.eval.metrics import resumen


def folds(y) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=experimento()["n_folds"], shuffle=True, random_state=semilla())
    return list(skf.split(np.zeros(len(y)), y))


def validar(modelo, X: pd.DataFrame, y: pd.Series, etiqueta: dict | None = None):
    """Devuelve (metricas por fold, predicciones fuera de muestra). Cada fold ajusta un clon nuevo."""
    oof = np.full(len(y), np.nan)
    filas = []
    for i, (tr, va) in enumerate(folds(y)):
        m = clone(modelo)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y.iloc[tr])
        seg = time.perf_counter() - t0
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        filas.append({**(etiqueta or {}), "fold": i, "segundos_ajuste": seg, **resumen(y.iloc[va], p)})
    return pd.DataFrame(filas), oof


def agregar(por_fold: pd.DataFrame, claves: list[str]) -> pd.DataFrame:
    """Media y desviacion estandar entre folds."""
    metricas = ["ap", "auroc", "brier", "bss", "log_loss", "pendiente", "intercepto", "prob_media", "segundos_ajuste"]
    g = por_fold.groupby(claves, sort=False)[metricas]
    media, de = g.mean(), g.std()
    de.columns = [f"{c}_de" for c in de.columns]
    return media.join(de).reset_index()
