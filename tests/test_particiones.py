"""Pruebas de M2: particiones disjuntas, estratificadas, selladas y prueba bloqueada."""
import pandas as pd
import pytest

from src.config import ruta
from src.data.load import cargar_prueba
from src.data.split import hash_particiones
from tests.conftest import requiere


@requiere("particiones")
def test_hash_sellado_no_cambia():
    part = pd.read_parquet(ruta("particiones"))
    assert hash_particiones(part) == ruta("hash_particiones").read_text().strip()


@requiere("particiones")
def test_conjuntos_disjuntos_y_completos():
    part = pd.read_parquet(ruta("particiones"))
    c = pd.read_parquet(ruta("cohorte"))
    assert part.index.is_unique and set(part.index) == set(c.index)
    pre = c.index[c["grupo"] == "prediabetes"]
    assert (part.loc[pre, "conjunto"] == "prediabetes").all()


@requiere("particiones")
def test_estratificacion_y_tamanos():
    part = pd.read_parquet(ruta("particiones")).join(pd.read_parquet(ruta("cohorte"))[["diabetes_declarada"]])
    prev = part.groupby("conjunto")["diabetes_declarada"].mean()
    assert abs(prev["desarrollo"] - prev["prueba"]) < 0.001
    tam = part["conjunto"].value_counts()
    assert abs(tam["prueba"] / (tam["prueba"] + tam["desarrollo"]) - 0.15) < 0.001


def test_prueba_bloqueada_sin_confirmacion():
    with pytest.raises(PermissionError):
        cargar_prueba()
