"""Pruebas del modelo congelado (se omiten hasta que exista el artefacto)."""
import numpy as np
import pytest

from src.config import ruta

ARTEFACTO = ruta("artefactos") / "modelo_final.joblib"
pytestmark = pytest.mark.skipif(not ARTEFACTO.exists(), reason="ejecute python -m src.experiments.m6_congelar")


def test_predictor_reproduce_el_calculo_manual():
    from src.data.load import cargar_desarrollo
    from src.models.predictor import PredictorDiabetes

    pred = PredictorDiabetes.cargar()
    X, _, _ = cargar_desarrollo("M-desplegado")
    muestra = X.sample(200, random_state=0)
    r = pred.predecir(muestra)
    manual = pred.a["calibrador"].predict(pred.a["modelo"].predict_proba(muestra[pred.variables])[:, 1])
    assert np.allclose(r["probabilidad"], manual)
    assert ((r["probabilidad"] >= 0) & (r["probabilidad"] <= 1)).all()
    assert set(r["nivel"]) <= {"bajo", "no_concluyente", "elevado"}
    assert (r["p_inferior"] <= r["p_superior"] + 1e-12).all()


def test_umbrales_ordenados():
    from src.models.predictor import PredictorDiabetes

    a = PredictorDiabetes.cargar().a
    assert 0 < a["umbral_bajo"] < a["umbral_alto"] < 1
