"""Convierte las respuestas del formulario a las 13 variables codificadas con que se entrenó el modelo
(mismas reglas que configs/variables.toml). 'no_se' y 'nunca_medido' pasan a faltante (NaN), igual que en el
BRFSS, donde el modelo los trata con su manejo nativo de faltantes."""
from __future__ import annotations

import math

import pandas as pd

from api.esquemas import Entrada

NAN = math.nan
SI_NO = {"si": 1.0, "no": 0.0, "no_se": NAN}
TABAQUISMO = {"diario": 1.0, "algunos_dias": 2.0, "exfumador": 3.0, "nunca": 4.0}          # _SMOKER3
EDUCACION = {"sin_colegio": 1.0, "colegio": 2.0, "superior_incompleta": 3.0, "universidad": 4.0}  # _EDUCAG
COLESTEROL = {"si": 1.0, "no": 0.0, "nunca_medido": NAN, "no_se": NAN}                     # _RFCHOL
IMC_HABITUAL = (15.0, 60.0)   # en entrenamiento el 99 % de las personas tenía un IMC entre 17 y 55


def grupo_edad(edad: int) -> float:
    """_AGEG5YR: 1 = 18-24, 2 = 25-29, ..., 12 = 75-79, 13 = 80 o más."""
    if edad < 25:
        return 1.0
    return float(min(13, (edad - 25) // 5 + 2))


def imc(e: Entrada) -> float:
    return e.peso_kg / (e.estatura_cm / 100) ** 2


def a_variables(e: Entrada) -> dict[str, float]:
    v = lambda x: x.value  # noqa: E731
    return {
        "edad_grupo": grupo_edad(e.edad),
        "sexo_mujer": 1.0 if e.sexo.value == "mujer" else 0.0,
        "imc": imc(e),
        "hipertension": SI_NO[v(e.hipertension)],
        "colesterol_alto": COLESTEROL[v(e.colesterol_alto)],
        "actividad_fisica": SI_NO[v(e.actividad_fisica)],
        "tabaquismo": TABAQUISMO[v(e.tabaquismo)],
        "alcohol_elevado": SI_NO[v(e.alcohol_elevado)],
        "frutas_diarias": SI_NO[v(e.frutas_diarias)],
        "verduras_diarias": SI_NO[v(e.verduras_diarias)],
        "acv": SI_NO[v(e.acv)],
        "cardiopatia": SI_NO[v(e.cardiopatia)],
        "educacion": EDUCACION[v(e.educacion)],
    }


def a_dataframe(e: Entrada, orden: list[str]) -> pd.DataFrame:
    fila = a_variables(e)
    faltan = set(orden) - set(fila)
    if faltan:
        raise ValueError(f"El modelo espera variables que el formulario no produce: {sorted(faltan)}")
    return pd.DataFrame([[fila[c] for c in orden]], columns=orden, dtype="float64")


# Texto que se muestra al explicar cada factor
ETIQUETAS = {
    "edad_grupo": "Edad", "sexo_mujer": "Sexo", "imc": "Índice de masa corporal",
    "hipertension": "Presión arterial alta", "colesterol_alto": "Colesterol alto",
    "actividad_fisica": "Actividad física", "tabaquismo": "Tabaco", "alcohol_elevado": "Consumo elevado de alcohol",
    "frutas_diarias": "Fruta todos los días", "verduras_diarias": "Verduras todos los días",
    "acv": "Antecedente de derrame cerebral", "cardiopatia": "Antecedente de infarto o enfermedad coronaria",
    "educacion": "Nivel de estudios",
}
_TEXTO = {"si": "Sí", "no": "No", "no_se": "No sabe", "nunca_medido": "Nunca medido", "hombre": "Hombre",
          "mujer": "Mujer", "diario": "Fuma todos los días", "algunos_dias": "Fuma algunos días",
          "exfumador": "Fumó antes", "nunca": "Nunca fumó", "sin_colegio": "Sin terminar el colegio",
          "colegio": "Colegio terminado", "superior_incompleta": "Estudios superiores sin terminar",
          "universidad": "Universidad terminada"}


def respuestas_legibles(e: Entrada) -> dict[str, str]:
    t = lambda x: _TEXTO[x.value]  # noqa: E731
    return {
        "edad_grupo": f"{e.edad} años", "sexo_mujer": t(e.sexo), "imc": f"{imc(e):.1f}".replace(".", ","),
        "hipertension": t(e.hipertension), "colesterol_alto": t(e.colesterol_alto),
        "actividad_fisica": t(e.actividad_fisica), "tabaquismo": t(e.tabaquismo),
        "alcohol_elevado": t(e.alcohol_elevado), "frutas_diarias": t(e.frutas_diarias),
        "verduras_diarias": t(e.verduras_diarias), "acv": t(e.acv), "cardiopatia": t(e.cardiopatia),
        "educacion": t(e.educacion),
    }
