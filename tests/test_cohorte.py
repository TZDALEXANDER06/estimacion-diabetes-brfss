"""Pruebas de M1: la cohorte reproduce exactamente el codebook y los conteos esperados."""
import numpy as np
import pandas as pd
import pytest

from src.config import RAIZ, grupos, ruta, variables
from src.data.build_cohort import recodificar
from tests.conftest import requiere

FREQ = RAIZ / "reports" / "frecuencias_crudas.csv"


def test_recodificar_mapa_y_nan():
    out = recodificar(pd.Series([1.0, 2.0, 9.0, np.nan]), {"mapa": {"1": 0, "2": 1}})
    assert out[0] == 0.0 and out[1] == 1.0
    assert np.isnan(out[2]) and np.isnan(out[3])


def test_recodificar_rango_cero_y_escala():
    out = recodificar(pd.Series([5.0, 88.0, 77.0]), {"rango": [1, 30], "cero_si": [88]})
    assert out[0] == 5.0 and out[1] == 0.0 and np.isnan(out[2])
    assert recodificar(pd.Series([2500.0]), {"rango": [1, 9999], "escala": 100})[0] == 25.0


def test_grupos_anidados_y_sin_fuga():
    g = grupos()
    assert set(g["M-core"]) < set(g["M-risk"]) < set(g["M-clin"]) < set(g["M-full"])
    assert [len(g[k]) for k in ["M-core", "M-risk", "M-clin", "M-full"]] == [6, 10, 13, 21]
    origenes = {variables()["features"][f]["origen"] for f in g["M-full"]}
    assert not origenes & set(variables()["fuga"]["excluidas"])


@pytest.mark.skipif(not FREQ.exists(), reason="ejecute python -m src.data.build_cohort")
def test_frecuencias_crudas_igual_al_codebook():
    cb = pd.read_csv(RAIZ / "configs" / "codebook_frecuencias.csv", dtype={"valor": str})
    fr = pd.read_csv(FREQ, dtype={"valor": str})
    assert "SIN_CATEGORIA" not in set(fr["valor"]), "hay codigos en el XPT que el codebook no documenta"
    m = cb.merge(fr, on=["variable", "valor"], how="outer", suffixes=("_codebook", "_xpt"))
    distintos = m[m["frecuencia_codebook"] != m["frecuencia_xpt"]]
    assert distintos.empty, distintos.to_string()


@requiere("cohorte")
def test_conteos_de_la_cohorte():
    c = pd.read_parquet(ruta("cohorte"))
    assert len(c) == 437_050
    assert (c["grupo"] == "prediabetes").sum() == 7_690
    m = c[c["grupo"] == "modelo"]
    assert len(m) == 429_360
    assert int(m["diabetes_declarada"].sum()) == 57_256
    assert c.loc[c["grupo"] == "prediabetes", "diabetes_declarada"].isna().all()


@requiere("cohorte")
def test_rangos_de_las_variables_recodificadas():
    c = pd.read_parquet(ruta("cohorte"))
    assert c["imc"].dropna().between(0.01, 99.99).all()
    assert c["edad_grupo"].dropna().between(1, 13).all()
    for col in ["dias_salud_mental", "dias_salud_fisica"]:
        assert c[col].dropna().between(0, 30).all()
    for col, regla in variables()["features"].items():
        if regla["tipo"] == "binaria":
            assert set(c[col].dropna().unique()) <= {0.0, 1.0}, col


def test_grupo_desplegado_son_13_variables_sin_fuga():
    g = grupos()
    assert len(g["M-desplegado"]) == 13 and "ingresos" not in g["M-desplegado"]
    assert len(g["M-desplegado"]) == 13 and set(g["M-risk"]) < set(g["M-desplegado"]) and "educacion" in g["M-desplegado"]
    assert not {"salud_general", "dias_salud_fisica", "dificultad_caminar"} & set(g["M-desplegado"])


@pytest.mark.skipif(not (RAIZ / "reports" / "v2025_verificacion_codebook.csv").exists(), reason="ejecute la validacion 2025")
def test_archivo_2025_coincide_con_su_codebook():
    c = pd.read_csv(RAIZ / "reports" / "v2025_verificacion_codebook.csv")
    assert len(c) > 50 and c["coincide"].all()
