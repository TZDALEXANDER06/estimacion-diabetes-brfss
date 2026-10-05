"""Unico punto de acceso a los datos ya particionados.

- cargar_desarrollo(): lo que se usa en las fases M3 a M6.
- cargar_prediabetes(): grupo de validacion (semana 6).
- cargar_prueba(): BLOQUEADO salvo confirmacion explicita; deja registro de cada apertura.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from src.config import grupos, ruta
from src.data.split import hash_particiones


def _datos() -> pd.DataFrame:
    cohorte = pd.read_parquet(ruta("cohorte"))
    part = pd.read_parquet(ruta("particiones"))
    if hash_particiones(part) != ruta("hash_particiones").read_text().strip():
        raise RuntimeError("Las particiones no coinciden con el hash sellado (configs/particiones.sha256).")
    return cohorte.join(part)


def _separar(df: pd.DataFrame, grupo: str):
    return df[grupos()[grupo]], df["diabetes_declarada"].astype(int), df["_LLCPWT"]


def cargar_desarrollo(grupo: str = "M-risk"):
    """Devuelve X, y, peso del conjunto de desarrollo para un grupo de variables."""
    df = _datos()
    return _separar(df[df["conjunto"] == "desarrollo"], grupo)


def cargar_prediabetes(grupo: str = "M-risk"):
    df = _datos()
    d = df[df["conjunto"] == "prediabetes"]
    return d[grupos()[grupo]], d["_LLCPWT"]


def cargar_prueba(grupo: str = "M-risk", *, confirmo_apertura_unica: bool = False, motivo: str = ""):
    """El conjunto de prueba se abre UNA sola vez, en la semana 6, con el modelo ya congelado."""
    if not confirmo_apertura_unica or not motivo:
        raise PermissionError("El conjunto de prueba esta sellado. Use confirmo_apertura_unica=True y un motivo.")
    registro = ruta("registro_prueba")
    registro.parent.mkdir(parents=True, exist_ok=True)
    with open(registro, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{grupo}\t{motivo}\n")
    df = _datos()
    return _separar(df[df["conjunto"] == "prueba"], grupo)
