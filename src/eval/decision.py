"""Curva de decision (beneficio neto) y derivacion de los dos cortes de resultado."""
from __future__ import annotations

import numpy as np
import pandas as pd


def beneficio_neto(y, p, t: float) -> float:
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    marcados = p >= t
    vp = np.sum(marcados & (y == 1))
    fp = np.sum(marcados & (y == 0))
    return vp / n - fp / n * t / (1 - t)


def curva_decision(y, p, umbrales=None) -> pd.DataFrame:
    """Beneficio neto del modelo frente a examinar a todos y a no examinar a nadie."""
    if umbrales is None:
        umbrales = np.round(np.arange(0.02, 0.401, 0.01), 2)
    y = np.asarray(y)
    prev = y.mean()
    return pd.DataFrame({
        "umbral": umbrales,
        "modelo": [beneficio_neto(y, p, t) for t in umbrales],
        "examinar_a_todos": [prev - (1 - prev) * t / (1 - t) for t in umbrales],
        "no_examinar": 0.0,
    })


def sensibilidad_especificidad(y, p, t: float) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(p[y == 1] >= t)), float(np.mean(p[y == 0] < t))


def umbral_bajo(y, p, sensibilidad_min: float = 0.90) -> float:
    """Mayor umbral que conserva al menos la sensibilidad pedida (zona baja segura para descartar)."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])
    return float(pos[int(np.floor((1 - sensibilidad_min) * len(pos)))])


def umbral_alto(y, p, especificidad_min: float = 0.90) -> float:
    """Menor umbral que alcanza al menos la especificidad pedida (zona elevada creible)."""
    neg = np.sort(np.asarray(p)[np.asarray(y) == 0])
    k = min(int(np.ceil(especificidad_min * len(neg))), len(neg) - 1)
    while np.mean(neg < neg[k]) < especificidad_min and k < len(neg) - 1:
        k += 1
    return float(neg[k])
