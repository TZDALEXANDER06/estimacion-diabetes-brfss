"""Variables del modelo de 18 preguntas (version 2 de la aplicacion web).

Construye las mismas columnas a partir del archivo BRFSS 2015 (entrenamiento) y del 2025 (validacion externa).
Los nombres de origen cambian entre ediciones; los codigos se armonizan aqui. La API construye estas mismas
columnas a partir de las respuestas del formulario (api/conversion18.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Orden de columnas con que se entrena el modelo (no cambiar sin reentrenar)
VARIABLES = (["edad", "mujer"] + [f"raza_{k}" for k in range(1, 6)] +
             ["imc", "hipertension", "med_presion", "colesterol", "control_colesterol", "salud_general", "renal",
              "vacuna_neumonia"] + [f"empleo_{k}" for k in range(1, 9)] +
             ["dificultad_caminar", "cardiopatia", "alcohol_semana"])

# Nombre de cada variable cruda en cada edicion de la encuesta
ORIGEN = {
    2015: {"objetivo": "DIABETE3", "edad": "_AGEG5YR", "sexo": "SEX", "raza": "_RACEGR3", "imc": "_BMI5",
           "rfhype": "_RFHYPE5", "bphigh": "BPHIGH4", "bpmeds": "BPMEDS", "toldhi": "TOLDHI2", "bloodcho": "BLOODCHO",
           "cholchk": "CHOLCHK", "genhlth": "GENHLTH", "renal": "CHCKIDNY", "neumonia": "PNEUVAC3",
           "empleo": "EMPLOY1", "caminar": "DIFFWALK", "michd": "_MICHD", "tragos": "_DRNKWEK", "peso": "_LLCPWT"},
    2025: {"objetivo": "DIABETE4", "edad": "_AGEG5YR", "sexo": "_SEX", "raza": "_RACEGR3", "imc": "_BMI5",
           "rfhype": "_RFHYPE6", "bphigh": "BPHIGH6", "bpmeds": "BPMEDS1", "toldhi": "TOLDHI3",
           "cholchk": "CHOLCHK3", "genhlth": "GENHLTH", "renal": "CHCKDNY2", "neumonia": "PNEUVAC4",
           "empleo": "EMPLOY1", "caminar": "DIFFWALK", "michd": "_MICHD", "tragos": "_DRNKWK3", "peso": "_LLCPWT"},
}

# Tiempo desde la ultima medicion de colesterol en la escala de 2015:
# 1 = menos de 1 ano, 2 = 1-2 anos, 3 = 2-5 anos, 4 = 5 anos o mas, 5 = nunca se lo midio.
CHOLCHK_2025 = {2: 1.0, 3: 2.0, 4: 3.0, 5: 3.0, 6: 3.0, 8: 4.0, 1: 5.0}
CORTES_TRAGOS = [-0.01, 0.0, 7.0, 14.0, 1e9]   # 0 ninguno, 1 de 1 a 7, 2 de 8 a 14, 3 de 15 o mas por semana


def columnas_crudas(anio: int) -> list[str]:
    return list(dict.fromkeys(ORIGEN[anio].values()))


def _si_no(s: pd.Series) -> pd.Series:
    return s.map({1.0: 1.0, 2.0: 0.0})


def _validos(s: pd.Series, codigos) -> pd.Series:
    return s.where(s.isin([float(c) for c in codigos]))


def _one_hot(s: pd.Series, prefijo: str, k_max: int) -> dict[str, np.ndarray]:
    return {f"{prefijo}_{k}": np.where(s.isna(), np.nan, (s == k).astype(float)) for k in range(1, k_max + 1)}


def tragos_a_categoria(tragos_semana: pd.Series) -> pd.Series:
    return pd.cut(tragos_semana, CORTES_TRAGOS, labels=False).astype(float)


def desde_brfss(raw: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Variables del modelo a partir de las columnas crudas de BRFSS 2015 o 2025."""
    o = ORIGEN[anio]
    c = lambda k: raw[o[k]]  # noqa: E731
    X = pd.DataFrame(index=raw.index)
    X["edad"] = _validos(c("edad"), range(1, 14))
    X["mujer"] = c("sexo").map({1.0: 0.0, 2.0: 1.0})
    for k, v in _one_hot(_validos(c("raza"), range(1, 6)), "raza", 5).items():
        X[k] = v
    X["imc"] = c("imc").where(c("imc") < 9999) / 100
    X["hipertension"] = c("rfhype").map({1.0: 0.0, 2.0: 1.0})
    X["med_presion"] = (_si_no(c("bpmeds")).where(c("bphigh") == 1, 0.0)
                        .where(c("bphigh").isin([1, 2, 3, 4])))
    nunca = (c("bloodcho") == 2) if anio == 2015 else (c("cholchk") == 1)
    X["colesterol"] = _si_no(c("toldhi")).where(~nunca, 2.0)        # 2 = nunca se lo midio
    if anio == 2015:
        X["control_colesterol"] = _validos(c("cholchk"), [1, 2, 3, 4]).where(~nunca, 5.0)
    else:
        X["control_colesterol"] = c("cholchk").map(CHOLCHK_2025)
    X["salud_general"] = _validos(c("genhlth"), range(1, 6))
    X["renal"] = _si_no(c("renal"))
    X["vacuna_neumonia"] = _si_no(c("neumonia"))
    for k, v in _one_hot(_validos(c("empleo"), range(1, 9)), "empleo", 8).items():
        X[k] = v
    X["dificultad_caminar"] = _si_no(c("caminar"))
    X["cardiopatia"] = _si_no(c("michd"))
    # El formato SAS guarda el 0 como 5,4e-79: se fuerza a 0 para que "ninguno" no caiga en el tramo de 1 a 7
    tragos = c("tragos").mask(c("tragos").abs() < 1e-6, 0.0)
    X["alcohol_semana"] = tragos_a_categoria(tragos.where(tragos < 99900) / 100)
    return X[VARIABLES].astype("float64")
