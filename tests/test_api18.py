"""Pruebas de la version 2 de la API (modelo de 18 preguntas, decision D14): validacion, equivalencia entre el
formulario y las variables del BRFSS, niveles, idiomas, saltos de preguntas y explicaciones."""
import math

import numpy as np
import pandas as pd
import pytest

from src.config import ruta

pytestmark = pytest.mark.skipif(not (ruta("artefactos") / "modelo_18_preguntas_2025.joblib").exists(),
                                reason="ejecute python -m src.experiments.m8_modelo_18")

BASE = {"edad": 55, "sexo": "mujer", "hispano": "no", "raza": "blanca", "estatura_cm": 160, "peso_kg": 80,
        "presion_alta": "si", "medicamento_presion": "si", "colesterol_alto": "no",
        "ultima_medicion_colesterol": "menos_1", "infarto": "no", "enfermedad_coronaria": "no",
        "enfermedad_renal": "no", "salud_general": "buena", "dificultad_caminar": "no",
        "situacion_laboral": "empleado", "vacuna_neumonia": "no", "tragos_semana": "ninguno"}
BAJO = {**BASE, "edad": 28, "sexo": "hombre", "estatura_cm": 178, "peso_kg": 72, "presion_alta": "no",
        "medicamento_presion": None, "colesterol_alto": "no", "ultima_medicion_colesterol": "de_2_a_5",
        "salud_general": "excelente", "tragos_semana": "1_7"}
ELEVADO = {**BASE, "edad": 66, "sexo": "hombre", "estatura_cm": 170, "peso_kg": 105, "colesterol_alto": "si",
           "infarto": "si", "enfermedad_renal": "si", "salud_general": "mala", "dificultad_caminar": "si",
           "situacion_laboral": "no_puede_trabajar", "vacuna_neumonia": "si"}
PROHIBIDAS = ["tienes diabetes", "usted tiene diabetes", "estás enfermo", "diagnóstico confirmado",
              "you have diabetes", "you are sick", "confirmed diagnosis"]


@pytest.fixture(scope="module")
def cliente():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_ficha_del_modelo_v2_en_dos_idiomas(cliente):
    es, en = cliente.get("/v2/modelo").json(), cliente.get("/v2/modelo?idioma=en").json()
    assert es["preguntas"] == 18 and len(es["variables"]) == 15
    assert 0 < es["corte_bajo"] < es["corte_alto"] < 1
    assert "no es un diagnóstico médico" in es["aviso"] and "not a medical diagnosis" in en["aviso"]
    assert cliente.get("/salud").json()["modelo_v2"] == "modelo_18_preguntas_2025.joblib"


@pytest.mark.parametrize("cambio", [{"edad": 17}, {"sexo": "otro"}, {"raza": "x"}, {"tragos_semana": "mucho"},
                                    {"situacion_laboral": "pirata"}, {"extra": 1},
                                    {"estatura_cm": 100, "peso_kg": 300}])
def test_rechaza_entradas_invalidas(cliente, cambio):
    assert cliente.post("/v2/prediccion", json={**BASE, **cambio}).status_code == 422


def test_rechaza_incompletas_e_idioma_desconocido(cliente):
    assert cliente.post("/v2/prediccion", json={k: v for k, v in BASE.items() if k != "salud_general"}).status_code == 422
    assert cliente.post("/v2/prediccion?idioma=fr", json=BASE).status_code == 422


@pytest.mark.parametrize("perfil,nivel", [(BAJO, "bajo"), (BASE, "no_concluyente"), (ELEVADO, "elevado")])
@pytest.mark.parametrize("idioma", ["es", "en"])
def test_alcanza_los_tres_niveles_sin_diagnosticar(cliente, perfil, nivel, idioma):
    r = cliente.post(f"/v2/prediccion?idioma={idioma}", json=perfil).json()
    assert r["nivel"] == nivel
    assert r["intervalo"]["inferior"] <= r["probabilidad"] <= r["intervalo"]["superior"]
    texto = " ".join([r["titulo"], r["mensaje"], r["frecuencia_natural"], r["aviso"], *r["advertencias"]]).lower()
    assert not any(f in texto for f in PROHIBIDAS)


def test_mismo_resultado_en_ambos_idiomas(cliente):
    es = cliente.post("/v2/prediccion?idioma=es", json=BASE).json()
    en = cliente.post("/v2/prediccion?idioma=en", json=BASE).json()
    assert es["probabilidad"] == en["probabilidad"] and es["nivel"] == en["nivel"]
    assert es["titulo"] != en["titulo"] and "Out of every 100" in en["frecuencia_natural"]


def test_formulario_equivale_a_las_variables_del_brfss():
    """Las mismas respuestas dadas como columnas del BRFSS 2015 y como formulario producen las mismas variables."""
    from api.conversion18 import a_dataframe
    from api.esquemas18 import Entrada18
    from src.models.preguntas18 import VARIABLES, desde_brfss
    raw = pd.DataFrame([{"DIABETE3": 1, "_AGEG5YR": 9, "SEX": 2, "_RACEGR3": 5, "_BMI5": 3125, "_RFHYPE5": 2,
                         "BPHIGH4": 1, "BPMEDS": 1, "TOLDHI2": 1, "BLOODCHO": 1, "CHOLCHK": 1, "GENHLTH": 4,
                         "CHCKIDNY": 2, "PNEUVAC3": 1, "EMPLOY1": 7, "DIFFWALK": 1, "_MICHD": 2, "_DRNKWEK": 300,
                         "_LLCPWT": 1.0}], dtype="float64")
    e = Entrada18(**{**BASE, "edad": 62, "hispano": "si", "colesterol_alto": "si", "salud_general": "regular",
                     "vacuna_neumonia": "si", "situacion_laboral": "jubilado", "dificultad_caminar": "si",
                     "tragos_semana": "1_7"})
    desde_form = a_dataframe(e, VARIABLES)
    pd.testing.assert_frame_equal(desde_brfss(raw, 2015).reset_index(drop=True), desde_form, check_exact=False,
                                  rtol=1e-9)


def test_cero_tragos_del_formato_sas_es_ninguno():
    """El XPT guarda el 0 como 5,4e-79: debe quedar en la categoria 'ninguno', igual que en el formulario."""
    from api.conversion18 import a_dataframe
    from api.esquemas18 import Entrada18
    from src.models.preguntas18 import desde_brfss
    raw = pd.DataFrame([{"DIABETE3": 3, "_AGEG5YR": 5, "SEX": 1, "_RACEGR3": 1, "_BMI5": 2500, "_RFHYPE5": 1,
                         "BPHIGH4": 3, "BPMEDS": None, "TOLDHI2": 2, "BLOODCHO": 1, "CHOLCHK": 1, "GENHLTH": 2,
                         "CHCKIDNY": 2, "PNEUVAC3": 2, "EMPLOY1": 1, "DIFFWALK": 2, "_MICHD": 2,
                         "_DRNKWEK": 5.397605346934028e-79, "_LLCPWT": 1.0}], dtype="float64")
    assert desde_brfss(raw, 2015)["alcohol_semana"].iloc[0] == 0.0
    e = Entrada18(**{**BAJO, "tragos_semana": "ninguno"})
    assert a_dataframe(e)["alcohol_semana"].iloc[0] == 0.0


def test_api_reproduce_el_predictor(cliente):
    from api import servicio18
    from api.conversion18 import a_dataframe
    from api.esquemas18 import Entrada18
    for perfil in (BAJO, BASE, ELEVADO):
        p = servicio18.predictor().predecir(a_dataframe(Entrada18(**perfil)))["probabilidad"].iloc[0]
        assert cliente.post("/v2/prediccion", json=perfil).json()["probabilidad"] == pytest.approx(p, abs=1e-4)


def test_saltos_de_preguntas(cliente):
    """Sin presion alta, la respuesta sobre medicamentos no cuenta; si nunca se midio el colesterol, tampoco
    la fecha de la ultima medicion."""
    sin_pa = {**BAJO, "presion_alta": "no"}
    a = cliente.post("/v2/prediccion", json={**sin_pa, "medicamento_presion": "si"}).json()
    b = cliente.post("/v2/prediccion", json={**sin_pa, "medicamento_presion": None}).json()
    assert a["probabilidad"] == b["probabilidad"]
    nunca = {**BASE, "colesterol_alto": "nunca_medido"}
    c = cliente.post("/v2/prediccion", json={**nunca, "ultima_medicion_colesterol": "mas_5"}).json()
    d = cliente.post("/v2/prediccion", json={**nunca, "ultima_medicion_colesterol": None}).json()
    assert c["probabilidad"] == d["probabilidad"]


def test_explicaciones_suman_la_salida_y_el_alcohol_nunca_protege():
    import xgboost as xgb
    from api import servicio18
    from api.conversion18 import a_dataframe
    from api.esquemas18 import Entrada18
    for perfil in (BAJO, BASE, ELEVADO, {**ELEVADO, "tragos_semana": "15_mas"}):
        e = Entrada18(**perfil)
        X = a_dataframe(e)
        booster = servicio18.predictor().a["modelo"].named_steps["modelo"].get_booster()
        dm = xgb.DMatrix(X, missing=np.nan)
        base = booster.predict(dm, pred_contribs=True)[0][-1]
        margen = booster.predict(dm, output_margin=True)[0]
        assert math.isclose(base + sum(servicio18.contribuciones(X).values()), margen, abs_tol=1e-3)
        f = servicio18.factores(X, e)
        assert all(x.variable != "alcohol_semana" for x in f.disminuyen)
        assert len(f.aumentan) <= 4 and len(f.disminuyen) <= 4
