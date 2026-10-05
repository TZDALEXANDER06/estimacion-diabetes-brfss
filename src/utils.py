"""Utilidades pequenas: guardar tablas, hashes y medir tiempos."""
from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src.config import ruta


def guardar_tabla(df: pd.DataFrame, nombre: str, decimales: int = 4) -> Path:
    """Guarda una tabla en reports/ como CSV (para analisis) y Markdown (para la memoria)."""
    carpeta = ruta("reportes")
    carpeta.mkdir(parents=True, exist_ok=True)
    df.to_csv(carpeta / f"{nombre}.csv", index=False)
    (carpeta / f"{nombre}.md").write_text(df.round(decimales).to_markdown(index=False), encoding="utf-8")
    return carpeta / f"{nombre}.csv"


def sha256_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def sha256_archivo(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


@contextmanager
def cronometro(etiqueta: str):
    t0 = time.perf_counter()
    yield
    print(f"[{etiqueta}] {time.perf_counter() - t0:,.1f} s")
