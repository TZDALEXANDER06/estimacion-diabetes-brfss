"""Lectura de los mejores hiperparametros encontrados en M4 (decision D5)."""
from __future__ import annotations

import json

from src.config import ruta

# M-risk se usa para los grupos pequenos; M-full para los grandes (decision D5)
REFERENCIA_DE_GRUPO = {"M-core": "M-risk", "M-risk": "M-risk", "M-clin": "M-full", "M-full": "M-full",
                       "M-full-sin-consecuencias": "M-full",
                       "M-desplegado": "M-risk"}


def mejores_parametros(modelo: str, grupo: str) -> dict:
    if modelo == "dummy":
        return {}
    datos = json.loads((ruta("reportes") / "m4_mejores_parametros.json").read_text(encoding="utf-8"))
    return dict(datos[modelo][REFERENCIA_DE_GRUPO[grupo]]["params"])
