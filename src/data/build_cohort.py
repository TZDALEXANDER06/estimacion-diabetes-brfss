"""M1 — Construye la cohorte de analisis a partir del archivo original del CDC (LLCP2015.XPT).

Uso:  python -m src.data.build_cohort

Produce:
  data/processed/cohorte.parquet     personas elegibles (modelo + prediabetes) con variables recodificadas
  reports/frecuencias_crudas.csv     frecuencias de los codigos originales (se comparan con el codebook)
  reports/flujo_exclusiones.csv      cuantas personas quedan en cada paso
  reports/prevalencias.csv           prevalencia cruda y ponderada
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RAIZ, ruta, variables
from src.utils import cronometro, guardar_tabla


def columnas_necesarias() -> list[str]:
    v = variables()
    cols = [v["objetivo"]["origen"]] + [f["origen"] for f in v["features"].values()] + v["diseno"]["columnas"]
    return list(dict.fromkeys(cols))


def leer_xpt(columnas: list[str], tam_bloque: int = 50_000) -> pd.DataFrame:
    """Lee el XPT por bloques conservando solo las columnas necesarias (el archivo pesa 1,1 GB)."""
    partes, inicio = [], 0
    for bloque in pd.read_sas(ruta("xpt"), format="xport", chunksize=tam_bloque, encoding="latin-1"):
        faltan = [c for c in columnas if c not in bloque.columns]
        if faltan:
            raise KeyError(f"Columnas ausentes en el XPT: {faltan}")
        parte = bloque[columnas].copy()
        parte.index = np.arange(inicio, inicio + len(parte))
        inicio += len(parte)
        partes.append(parte)
    df = pd.concat(partes)
    df.index.name = "fila_id"  # posicion en el archivo original: identificador estable
    return df


def frecuencias_crudas(df: pd.DataFrame, codebook: pd.DataFrame) -> pd.DataFrame:
    """Cuenta los codigos originales con las mismas categorias del codebook (incluye rangos y BLANK)."""
    filas = []
    for var, cb in codebook.groupby("variable", sort=False):
        s = df[var]
        etiquetas = pd.Series(pd.NA, index=s.index, dtype="object")
        for valor in cb["valor"]:
            if valor == "BLANK":
                etiquetas[s.isna()] = valor
            elif " - " in valor:
                lo, hi = (float(x) for x in valor.split(" - "))
                etiquetas[(s >= lo) & (s <= hi)] = valor
            else:
                etiquetas[s == float(valor)] = valor
        for valor, n in etiquetas.fillna("SIN_CATEGORIA").value_counts().items():
            filas.append((var, valor, int(n)))
    return pd.DataFrame(filas, columns=["variable", "valor", "frecuencia"])


def recodificar(s: pd.Series, regla: dict) -> pd.Series:
    """Aplica la regla de configs/variables.toml. Todo lo no previsto pasa a NaN."""
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    if "mapa" in regla:
        for origen, destino in regla["mapa"].items():
            out[s == float(origen)] = destino
    if "validos" in regla:
        mask = s.isin([float(x) for x in regla["validos"]])
        out[mask] = s[mask]
    if "rango" in regla:
        lo, hi = regla["rango"]
        mask = (s >= lo) & (s <= hi)
        out[mask] = s[mask]
    for codigo in regla.get("cero_si", []):
        out[s == float(codigo)] = 0.0
    if "escala" in regla:
        out = out / regla["escala"]
    return out


def construir(df: pd.DataFrame):
    v = variables()
    obj = v["objetivo"]
    cod = df[obj["origen"]]
    es_pos, es_neg, es_pre = cod.isin(obj["positivo"]), cod.isin(obj["negativo"]), cod.isin(obj["prediabetes"])
    elegible = es_pos | es_neg | es_pre

    flujo = pd.DataFrame([
        ("Entrevistas en el archivo original", len(df)),
        ("Excluidas: diabetes solo durante el embarazo (codigo 2)", int((cod == 2).sum())),
        ("Excluidas: no sabe (codigo 7)", int((cod == 7).sum())),
        ("Excluidas: rechaza (codigo 9)", int((cod == 9).sum())),
        ("Excluidas: sin respuesta (blanco)", int(cod.isna().sum())),
        ("Elegibles", int(elegible.sum())),
        ("Reservadas como grupo de validacion: prediabetes (codigo 4)", int(es_pre.sum())),
        ("Disponibles para el modelo (codigos 1 y 3)", int((es_pos | es_neg).sum())),
        ("  con diabetes declarada (codigo 1)", int(es_pos.sum())),
        ("  sin diagnostico declarado (codigo 3)", int(es_neg.sum())),
    ], columns=["paso", "personas"])

    base = df.loc[elegible].copy()
    cohorte = pd.DataFrame(index=base.index)
    cohorte["grupo"] = np.where(base[obj["origen"]].isin(obj["prediabetes"]), "prediabetes", "modelo")
    cohorte["diabetes_declarada"] = np.where(
        base[obj["origen"]].isin(obj["positivo"]), 1.0,
        np.where(base[obj["origen"]].isin(obj["negativo"]), 0.0, np.nan))
    for nombre, regla in v["features"].items():
        cohorte[nombre] = recodificar(base[regla["origen"]], regla)
    for c in v["diseno"]["columnas"]:
        cohorte[c] = base[c]

    w = base["_LLCPWT"]
    pos = base[obj["origen"]].isin(obj["positivo"])
    modelo = cohorte["grupo"] == "modelo"
    prev = pd.DataFrame([
        ("Elegibles (1, 3 y 4)", pos.mean(), (w * pos).sum() / w.sum()),
        ("Disponibles para el modelo (1 y 3)", pos[modelo].mean(),
         (w[modelo] * pos[modelo]).sum() / w[modelo].sum()),
    ], columns=["poblacion", "prevalencia_cruda", "prevalencia_ponderada"])
    return cohorte, flujo, prev


def main() -> None:
    codebook = pd.read_csv(RAIZ / "configs" / "codebook_frecuencias.csv", dtype={"valor": str})
    with cronometro("lectura del XPT"):
        df = leer_xpt(columnas_necesarias())
    guardar_tabla(frecuencias_crudas(df, codebook), "frecuencias_crudas")
    cohorte, flujo, prev = construir(df)
    guardar_tabla(flujo, "flujo_exclusiones")
    guardar_tabla(prev, "prevalencias")
    destino = ruta("cohorte")
    destino.parent.mkdir(parents=True, exist_ok=True)
    cohorte.to_parquet(destino)
    print(flujo.to_string(index=False))
    print(prev.to_string(index=False))
    print(f"Cohorte guardada: {destino} ({len(cohorte):,} filas, {cohorte.shape[1]} columnas)")


if __name__ == "__main__":
    main()
