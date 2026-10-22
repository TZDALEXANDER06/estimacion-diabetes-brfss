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


def test_ajuste_de_intercepto_desplaza_en_escala_logit():
    from src.data.load import cargar_desarrollo
    from src.eval.metrics import logit
    from src.models.predictor import PredictorDiabetes

    base = PredictorDiabetes.cargar()
    X, _, _ = cargar_desarrollo("M-desplegado")
    muestra = X.sample(200, random_state=1)
    r0 = base.predecir(muestra)
    r1 = PredictorDiabetes({**base.a, "ajuste_intercepto": 0.2}).predecir(muestra)
    assert np.allclose(logit(r1["probabilidad"]) - logit(r0["probabilidad"]), 0.2, atol=1e-6)
    assert (r1["p_inferior"] <= r1["p_superior"] + 1e-12).all()
    # el orden de riesgo no cambia
    assert (np.argsort(r0["probabilidad"].to_numpy()) == np.argsort(r1["probabilidad"].to_numpy())).all()


def test_modelo_100_para_la_web_es_coherente_con_el_evaluado():
    """D12: el modelo reentrenado con el 100 % usa las mismas variables y casi las mismas probabilidades."""
    from src.data.load import cargar_desarrollo
    from src.models.predictor import PredictorDiabetes

    ruta_web = ruta("artefactos") / "modelo_final_100_2025.joblib"
    if not ruta_web.exists():
        pytest.skip("ejecute python -m src.experiments.m7_reentrenar_100")
    web, evaluado = PredictorDiabetes.cargar(ruta_web), PredictorDiabetes.cargar()
    assert web.variables == evaluado.variables
    assert 0 < web.a["umbral_bajo"] < web.a["umbral_alto"] < 1
    X, _, _ = cargar_desarrollo("M-desplegado")
    muestra = X.sample(2000, random_state=2)
    p_web = web.predecir(muestra)["probabilidad"].to_numpy()
    p_eval = evaluado.predecir(muestra)["probabilidad"].to_numpy()
    assert np.corrcoef(p_web, p_eval)[0, 1] > 0.98


def test_umbrales_ordenados():
    from src.models.predictor import PredictorDiabetes

    a = PredictorDiabetes.cargar().a
    assert 0 < a["umbral_bajo"] < a["umbral_alto"] < 1
