"""Pruebas de M3: las metricas dan el resultado conocido en casos construidos a mano."""
import numpy as np
import pytest

from src.eval.calibration import Isotonica, Platt, VennAbersCal
from src.eval.decision import beneficio_neto, sensibilidad_especificidad, umbral_alto, umbral_bajo
from src.eval.metrics import (brier_skill_score, cumple_calibracion, intercepto_calibracion,
                              pendiente_calibracion, resumen)

RNG = np.random.default_rng(0)


def _simular(n=200_000, sesgo=0.0, escala=1.0):
    z = RNG.normal(0, 1.5, n)
    p_real = 1 / (1 + np.exp(-(-2 + z)))
    y = (RNG.random(n) < p_real).astype(int)
    p_modelo = 1 / (1 + np.exp(-(escala * np.log(p_real / (1 - p_real)) + sesgo)))
    return y, p_real, p_modelo


def test_predictor_perfecto_y_constante():
    y = np.array([0, 0, 0, 1, 1])
    r = resumen(y, y * 0.98 + 0.01)
    assert r["ap"] == pytest.approx(1.0) and r["auroc"] == pytest.approx(1.0)
    c = resumen(y, np.full(5, 0.4))
    assert c["auroc"] == pytest.approx(0.5) and c["ap"] == pytest.approx(0.4)


def test_modelo_calibrado_tiene_pendiente_1_e_intercepto_0():
    y, p, _ = _simular()
    assert pendiente_calibracion(y, p) == pytest.approx(1.0, abs=0.03)
    assert intercepto_calibracion(y, p) == pytest.approx(0.0, abs=0.03)
    assert cumple_calibracion(pendiente_calibracion(y, p), intercepto_calibracion(y, p))


def test_modelo_inflado_tiene_intercepto_negativo():
    y, _, q = _simular(sesgo=1.0)
    assert intercepto_calibracion(y, q) == pytest.approx(-1.0, abs=0.05)
    assert not cumple_calibracion(pendiente_calibracion(y, q), intercepto_calibracion(y, q))


def test_modelo_demasiado_extremo_tiene_pendiente_menor_a_1():
    y, _, q = _simular(escala=1.5)
    assert pendiente_calibracion(y, q) == pytest.approx(1 / 1.5, abs=0.03)


def test_brier_skill_de_predecir_la_prevalencia_es_cero():
    y, _, _ = _simular(n=50_000)
    assert brier_skill_score(y, np.full(len(y), y.mean())) == pytest.approx(0.0, abs=1e-9)


def test_beneficio_neto_de_examinar_a_todos_y_a_nadie():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    t, prev = 0.10, 0.2
    assert beneficio_neto(y, np.ones(10), t) == pytest.approx(prev - (1 - prev) * t / (1 - t))
    assert beneficio_neto(y, np.zeros(10), t) == pytest.approx(0.0)


def test_umbrales_cumplen_sensibilidad_y_especificidad():
    y, p, _ = _simular(n=50_000)
    tb, ta = umbral_bajo(y, p, 0.90), umbral_alto(y, p, 0.90)
    assert sensibilidad_especificidad(y, p, tb)[0] >= 0.90
    assert sensibilidad_especificidad(y, p, ta)[1] >= 0.90
    assert tb < ta


@pytest.mark.parametrize("metodo", [Platt, Isotonica, VennAbersCal])
def test_calibradores_corrigen_un_modelo_inflado(metodo):
    y, _, q = _simular(n=60_000, sesgo=1.0)
    m = len(y) // 2
    cal = metodo().fit(q[:m], y[:m])
    assert abs(intercepto_calibracion(y[m:], cal.predict(q[m:]))) < 0.10


def test_venn_abers_entrega_intervalo_ordenado():
    y, _, p = _simular(n=20_000)
    _, p0, p1 = VennAbersCal().fit(p[:10_000], y[:10_000]).predict_intervalo(p[10_000:])
    assert np.all(p0 <= p1 + 1e-12)


def test_pendiente_no_definida_con_prediccion_constante():
    y = np.array([0, 1, 0, 0, 1])
    r = resumen(y, np.full(5, 0.4))
    assert np.isnan(r["pendiente"]) and np.isfinite(r["intercepto"])
