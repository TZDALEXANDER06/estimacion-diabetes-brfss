"""Configuracion central: rutas del repositorio, semilla y definicion de variables."""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


@lru_cache
def experimento() -> dict:
    with open(RAIZ / "configs" / "experimento.toml", "rb") as f:
        return tomllib.load(f)


@lru_cache
def variables() -> dict:
    with open(RAIZ / "configs" / "variables.toml", "rb") as f:
        return tomllib.load(f)


def ruta(clave: str) -> Path:
    return RAIZ / experimento()["rutas"][clave]


def semilla() -> int:
    return int(experimento()["semilla"])


def grupos() -> dict[str, list[str]]:
    """Grupos anidados: cada uno contiene al anterior."""
    g = variables()["grupos"]
    core = list(g["M_core"])
    risk = core + list(g["M_risk"])
    clin = risk + list(g["M_clin"])
    full = clin + list(g["M_full"])
    sin_consecuencias = [v for v in full if v not in g["posibles_consecuencias"]]
    desplegado = risk + ["acv", "cardiopatia", "educacion"]   # decisiones D9 y D10: modelo que se publica (13 variables)
    return {"M-desplegado": desplegado, "M-core": core, "M-risk": risk, "M-clin": clin, "M-full": full, "M-full-sin-consecuencias": sin_consecuencias}


def tipos_features() -> dict[str, str]:
    return {k: v["tipo"] for k, v in variables()["features"].items()}
