"""Metricas de discriminacion y calibracion para un modelo probabilistico binario.

Jerarquia del proyecto:
  nivel 0 (admision): pendiente e intercepto de calibracion
  nivel 1 (seleccion): precision promedio (AP)
  nivel 2 (decision): beneficio neto (ver src/eval/decision.py)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

_EPS = 1e-6


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-z))


def regresion_logistica_1d(z, y, offset_fijo: bool = False, iteraciones: int = 100):
    """Ajusta y ~ a + b*z por Newton-Raphson. Si offset_fijo, b = 1 y solo se estima a."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    a, b = 0.0, 1.0
    for _ in range(iteraciones):
        mu = _sigmoide(a + b * z)
        w = mu * (1 - mu) + 1e-12
        r = y - mu
        if offset_fijo:
            paso = np.sum(r) / np.sum(w)
            a += paso
            if abs(paso) < 1e-10:
                break
        else:
            g = np.array([np.sum(r), np.sum(r * z)])
            h = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z)]])
            paso = np.linalg.solve(h, g)
            a, b = a + paso[0], b + paso[1]
            if np.max(np.abs(paso)) < 1e-10:
                break
    return a, b


def pendiente_calibracion(y, p) -> float:
    """1 = calibrado; <1 = probabilidades demasiado extremas; >1 = demasiado moderadas.
    No esta definida si todas las predicciones son iguales (por ejemplo, el clasificador base): devuelve NaN."""
    z = logit(p)
    if np.ptp(z) < 1e-9:
        return float("nan")
    return regresion_logistica_1d(z, y)[1]


def intercepto_calibracion(y, p) -> float:
    """Calibracion global (pendiente fija en 1). 0 = calibrado; <0 = el modelo sobrestima."""
    return regresion_logistica_1d(logit(p), y, offset_fijo=True)[0]


def brier_skill_score(y, p) -> float:
    """Mejora del Brier frente a predecir siempre la prevalencia (0 = no mejora, 1 = perfecto)."""
    y = np.asarray(y, float)
    prev = y.mean()
    return 1 - brier_score_loss(y, p) / (prev * (1 - prev))


def resumen(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": int(len(y)),
        "prevalencia": float(y.mean()),
        "prob_media": float(p.mean()),
        "ap": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "bss": float(brier_skill_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, _EPS, 1 - _EPS))),
        "pendiente": float(pendiente_calibracion(y, p)),
        "intercepto": float(intercepto_calibracion(y, p)),
    }


def cumple_calibracion(pendiente: float, intercepto: float, tol_intercepto: float = 0.10) -> bool:
    """Requisito de admision del proyecto (decision D4)."""
    return 0.90 <= pendiente <= 1.10 and abs(intercepto) <= tol_intercepto
