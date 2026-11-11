"""Pruebas de la API (plan, seccion 10.8): validacion de entradas, coincidencia con el pipeline evaluado,
los tres niveles, lenguaje no diagnostico, explicaciones y tiempo de respuesta."""
import math
import time

import numpy as np
import pytest

from src.config import ruta

pytestmark = pytest.mark.skipif(not (ruta("artefactos") / "modelo_final_100_2025.joblib").exists(),
                                reason="ejecute python -m src.experiments.m7_reentrenar_100")

BASE = {"edad": 52, "sexo": "mujer", "estatura_cm": 160, "peso_kg": 78, "hipertension": "si",
        "colesterol_alto": "no", "actividad_fisica": "si", "tabaquismo": "nunca", "alcohol_elevado": "no",
        "frutas_diarias": "si", "verduras_diarias": "si", "acv": "no", "cardiopatia": "no", "educacion": "colegio"}
BAJO = {**BASE, "edad": 25, "sexo": "hombre", "estatura_cm": 178, "peso_kg": 70, "hipertension": "no",
        "educacion": "universidad"}
ELEVADO = {**BASE, "edad": 68, "sexo": "hombre", "estatura_cm": 170, "peso_kg": 108, "colesterol_alto": "si",
           "actividad_fisica": "no", "tabaquismo": "exfumador", "cardiopatia": "si", "educacion": "sin_colegio"}
PROHIBIDAS = ["tienes diabetes", "usted tiene diabetes", "estás enfermo", "diagnóstico confirmado"]


@pytest.fixture(scope="module")
def cliente():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_salud_y_ficha_del_modelo(cliente):
    assert cliente.get("/salud").json()["estado"] == "ok"
    m = cliente.get("/modelo").json()
    assert len(m["variables"]) == 13 and 0 < m["corte_bajo"] < m["corte_alto"] < 1


@pytest.mark.parametrize("cambio", [{"edad": 10}, {"edad": 150}, {"estatura_cm": 20}, {"peso_kg": 5},
                                    {"sexo": "otro"}, {"tabaquismo": "a veces"}, {"extra": 1},
                                    {"estatura_cm": 100, "peso_kg": 300}])
def test_rechaza_entradas_invalidas(cliente, cambio):
    assert cliente.post("/prediccion", json={**BASE, **cambio}).status_code == 422


def test_rechaza_respuestas_incompletas(cliente):
    incompleto = {k: v for k, v in BASE.items() if k != "educacion"}
    assert cliente.post("/prediccion", json=incompleto).status_code == 422


@pytest.mark.parametrize("perfil,nivel", [(BAJO, "bajo"), (BASE, "no_concluyente"), (ELEVADO, "elevado")])
def test_alcanza_los_tres_niveles_y_comunica_sin_diagnosticar(cliente, perfil, nivel):
    r = cliente.post("/prediccion", json=perfil).json()
    assert r["nivel"] == nivel
    assert r["intervalo"]["inferior"] <= r["probabilidad"] <= r["intervalo"]["superior"]
    assert "no es un diagnóstico médico" in r["aviso"]
    texto = " ".join([r["titulo"], r["mensaje"], r["frecuencia_natural"], r["aviso"], *r["advertencias"]]).lower()
    assert not any(f in texto for f in PROHIBIDAS)


def test_coincide_con_el_pipeline_en_casos_de_referencia(cliente):
    """Personas reales del desarrollo, reconstruidas como respuestas del formulario: la API debe dar
    exactamente la probabilidad del predictor sobre la fila original."""
    from src.data.load import cargar_desarrollo
    from api.servicio import predictor
    X, _, _ = cargar_desarrollo("M-desplegado")
    X = X.dropna(subset=["edad_grupo", "imc", "tabaquismo", "alcohol_elevado", "frutas_diarias", "verduras_diarias",
                         "actividad_fisica", "educacion"]).sample(300, random_state=3)
    si_no = {1.0: "si", 0.0: "no"}
    esperado = predictor().predecir(X)["probabilidad"].to_numpy()
    obtenido = []
    for _, f in X.iterrows():
        g = int(f.edad_grupo)
        edad = 20 if g == 1 else 25 + 5 * (g - 2) + 2
        cuerpo = {"edad": edad, "sexo": "mujer" if f.sexo_mujer == 1 else "hombre", "estatura_cm": 170.0,
                  "peso_kg": float(f.imc) * 1.7 ** 2,
                  "hipertension": "no_se" if math.isnan(f.hipertension) else si_no[f.hipertension],
                  "colesterol_alto": "nunca_medido" if math.isnan(f.colesterol_alto) else si_no[f.colesterol_alto],
                  "actividad_fisica": si_no[f.actividad_fisica],
                  "tabaquismo": {1: "diario", 2: "algunos_dias", 3: "exfumador", 4: "nunca"}[int(f.tabaquismo)],
                  "alcohol_elevado": si_no[f.alcohol_elevado], "frutas_diarias": si_no[f.frutas_diarias],
                  "verduras_diarias": si_no[f.verduras_diarias],
                  "acv": "no_se" if math.isnan(f.acv) else si_no[f.acv],
                  "cardiopatia": "no_se" if math.isnan(f.cardiopatia) else si_no[f.cardiopatia],
                  "educacion": {1: "sin_colegio", 2: "colegio", 3: "superior_incompleta", 4: "universidad"}[int(f.educacion)]}
        r = cliente.post("/prediccion", json=cuerpo)
        assert r.status_code == 200, r.text
        obtenido.append(r.json()["probabilidad"])
    assert np.allclose(obtenido, esperado, atol=1e-4)


def test_explicaciones_suman_la_salida_del_modelo_y_respetan_la_lista_blanca():
    from api import conversion as cv
    from api.esquemas import Entrada
    from api.servicio import contribuciones, estimar, predictor
    for perfil in (BAJO, BASE, ELEVADO, {**BASE, "alcohol_elevado": "si"}):
        e = Entrada.model_validate(perfil)
        X = cv.a_dataframe(e, predictor().variables)
        cruda = predictor().a["modelo"].predict_proba(X)[0, 1]
        assert math.isclose(contribuciones(X).sum(), math.log(cruda / (1 - cruda)), abs_tol=1e-3)
        r = estimar(e)
        assert all(f.variable != "alcohol_elevado" for f in r.factores.disminuyen)
        assert len(r.factores.aumentan) <= 4 and len(r.factores.disminuyen) <= 4


def test_advierte_imc_fuera_de_rango_y_respuestas_no_se(cliente):
    r = cliente.post("/prediccion", json={**BASE, "peso_kg": 175, "acv": "no_se"}).json()
    assert len(r["advertencias"]) == 2


def test_tiempo_de_respuesta(cliente):
    cliente.post("/prediccion", json=BASE)
    inicio = time.perf_counter()
    for _ in range(20):
        cliente.post("/prediccion", json=BASE)
    assert (time.perf_counter() - inicio) / 20 < 0.5


def test_sirve_la_pagina_web_sin_tapar_la_api(cliente):
    from api.main import CARPETA_WEB
    if not (CARPETA_WEB / "index.html").exists():
        pytest.skip("no esta la carpeta web")
    r = cliente.get("/")
    assert r.status_code == 200 and "panel-calcular" in r.text and "no es un diagnóstico" in r.text.lower()
    assert cliente.get("/salud").json()["estado"] == "ok"
    assert cliente.post("/prediccion", json=BASE).status_code == 200
