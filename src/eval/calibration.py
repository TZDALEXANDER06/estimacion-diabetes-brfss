"""Metodos de calibracion que se comparan en M6. Todos se ajustan sobre predicciones fuera de muestra."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from src.eval.metrics import _sigmoide, logit, regresion_logistica_1d


class SinCalibrar:
    nombre = "sin_calibrar"

    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, float)


class Platt:
    """Escalado de Platt sobre el logit de la probabilidad (2 parametros)."""
    nombre = "platt"

    def fit(self, p, y):
        self.a_, self.b_ = regresion_logistica_1d(logit(p), y)
        return self

    def predict(self, p):
        return _sigmoide(self.a_ + self.b_ * logit(p))


class Isotonica:
    nombre = "isotonica"

    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.iso_.predict(p)


class VennAbersCal:
    """Predictor Venn-Abers inductivo: probabilidad calibrada y un intervalo [p0, p1]."""
    nombre = "venn_abers"

    def fit(self, p, y):
        from venn_abers import VennAbers
        p = np.asarray(p, float)
        self.va_ = VennAbers().fit(np.c_[1 - p, p], np.asarray(y, int))
        return self

    def predict(self, p):
        return self.predict_intervalo(p)[0]

    def predict_intervalo(self, p):
        p = np.asarray(p, float)
        p_prima, p0p1 = self.va_.predict_proba(np.c_[1 - p, p])
        return p_prima[:, 1], p0p1[:, 0], p0p1[:, 1]


METODOS = {c.nombre: c for c in (SinCalibrar, Platt, Isotonica, VennAbersCal)}
