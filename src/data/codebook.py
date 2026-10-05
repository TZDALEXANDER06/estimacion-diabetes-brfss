"""Extrae del BRFSS 2015 Codebook Report (PDF oficial del CDC) las tablas de valores y frecuencias.

La salida (configs/codebook_frecuencias.csv) es el "oráculo" contra el que se prueban las frecuencias
crudas del archivo XPT: si no coinciden, la lectura o la codificación están mal.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_FREQ = re.compile(r"^[\d,]+$")
_DEC = re.compile(r"^\d+\.\d+$")
_VALUE = re.compile(r"^(\d+|\d+ - \d+|BLANK)$")


def _lines(pdf_path: Path) -> list[str]:
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    text = "\n".join(page.get_text() for page in doc)
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def parse_variable(lines: list[str], var: str) -> pd.DataFrame:
    """Devuelve (valor, etiqueta, frecuencia) para una variable del codebook."""
    key = f"SAS Variable Name: {var}"
    starts = [i for i, ln in enumerate(lines) if ln == key]
    if not starts:
        raise KeyError(var)
    i = starts[-1] + 1
    end = next((j for j in range(i, len(lines)) if lines[j].startswith("SAS Variable Name:")), len(lines))
    block = lines[i:end]
    rows, j = [], 0
    while j < len(block):
        ln = block[j]
        if _VALUE.match(ln) and not (j + 2 < len(block) and _DEC.match(block[j + 1])):
            value, label, k = ln, [], j + 1
            while k < len(block):
                if _FREQ.match(block[k]) and k + 2 < len(block) and _DEC.match(block[k + 1]) and _DEC.match(block[k + 2]):
                    rows.append((value, " ".join(label), int(block[k].replace(",", ""))))
                    j = k + 3
                    break
                if value == "BLANK" and _FREQ.match(block[k]) and not label[-1:] == ["Value"]:
                    rows.append((value, " ".join(label), int(block[k].replace(",", ""))))
                    j = k + 1
                    break
                if _VALUE.match(block[k]) and label:  # empezo otro valor sin frecuencia
                    j = k
                    break
                label.append(block[k])
                k += 1
            else:
                j = k
        else:
            j += 1
    return pd.DataFrame(rows, columns=["valor", "etiqueta", "frecuencia"]).assign(variable=var)


def extract(pdf_path: Path, variables: list[str]) -> pd.DataFrame:
    lines = _lines(pdf_path)
    return pd.concat([parse_variable(lines, v) for v in variables], ignore_index=True)[
        ["variable", "valor", "etiqueta", "frecuencia"]
    ]
