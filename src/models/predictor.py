"""Predictor congelado: es lo unico que usara la API. Carga el artefacto y devuelve probabilidad,
intervalo Venn-Abers y nivel de resultado."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ruta
from src.eval.metrics import _sigmoide, logit


class PredictorDiabetes:
    def __init__(self, artefacto: dict):
        self.a = artefacto

    @classmethod
    def cargar(cls, path: Path | None = None) -> "PredictorDiabetes":
        return cls(joblib.load(path or ruta("artefactos") / "modelo_final.joblib"))

    @property
    def variables(self) -> list[str]:
        return list(self.a["variables"])

    def predecir(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.variables]
        cruda = self.a["modelo"].predict_proba(X)[:, 1]
        p = self.a["calibrador"].predict(cruda)
        _, p0, p1 = self.a["venn_abers"].predict_intervalo(cruda)
        delta = self.a.get("ajuste_intercepto", 0.0)   # decision D11: actualizacion para 2025 (0 = modelo original)
        if delta:
            p, p0, p1 = (_sigmoide(logit(v) + delta) for v in (p, p0, p1))
        tb, ta = self.a["umbral_bajo"], self.a["umbral_alto"]
        cruza = ((p0 < tb) & (p1 >= tb)) | ((p0 < ta) & (p1 >= ta))
        nivel = np.where(p < tb, "bajo", np.where(p >= ta, "elevado", "no_concluyente"))
        nivel = np.where(cruza | ((p1 - p0) > self.a["ancho_intervalo_max"]), "no_concluyente", nivel)
        return pd.DataFrame({"probabilidad": p, "p_inferior": p0, "p_superior": p1, "nivel": nivel}, index=X.index)
