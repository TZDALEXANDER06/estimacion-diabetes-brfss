"""Convierte las 18 respuestas del formulario v2 en las columnas del modelo (mismas reglas que
src/models/preguntas18.py). 'no_se' pasa a faltante (NaN), igual que 'no sabe' en el BRFSS."""
from __future__ import annotations

import math

import pandas as pd

from api.conversion import grupo_edad
from api.esquemas18 import Entrada18
from src.models.preguntas18 import VARIABLES

NAN = math.nan
SI_NO = {"si": 1.0, "no": 0.0, "no_se": NAN}
RAZA = {"blanca": 1.0, "negra": 2.0, "asiatica": 3.0, "indigena": 3.0, "otra": 3.0, "multirracial": 4.0, "mestiza": 4.0, "no_se": NAN}
COLESTEROL = {"si": 1.0, "no": 0.0, "nunca_medido": 2.0, "no_se": NAN}
ULTIMA = {"menos_1": 1.0, "de_1_a_2": 2.0, "de_2_a_5": 3.0, "mas_5": 4.0, "no_se": NAN}
SALUD = {"excelente": 1.0, "muy_buena": 2.0, "buena": 3.0, "regular": 4.0, "mala": 5.0}
EMPLEO = {"empleado": 1, "independiente": 2, "sin_trabajo_mas_1": 3, "sin_trabajo_menos_1": 4, "hogar": 5,
          "estudiante": 6, "jubilado": 7, "no_puede_trabajar": 8}
TRAGOS = {"ninguno": 0.0, "1_7": 1.0, "8_14": 2.0, "15_mas": 3.0}
IMC_HABITUAL = (15.0, 60.0)

# Grupos para explicar el resultado: las columnas one-hot se suman en un solo factor
GRUPOS = {"edad": ["edad"], "sexo": ["mujer"], "raza": [f"raza_{k}" for k in range(1, 6)], "imc": ["imc"],
          "hipertension": ["hipertension"], "med_presion": ["med_presion"], "colesterol": ["colesterol"],
          "control_colesterol": ["control_colesterol"], "salud_general": ["salud_general"], "renal": ["renal"],
          "vacuna_neumonia": ["vacuna_neumonia"], "empleo": [f"empleo_{k}" for k in range(1, 9)],
          "dificultad_caminar": ["dificultad_caminar"], "cardiopatia": ["cardiopatia"],
          "alcohol_semana": ["alcohol_semana"]}


def imc(e: Entrada18) -> float:
    return e.peso_kg / (e.estatura_cm / 100) ** 2


def grupo_raza(e: Entrada18) -> float:
    """_RACEGR3: 1 blanca, 2 negra, 3 otra, 4 multirracial (todas no hispanas), 5 hispana."""
    if e.hispano.value == "si":
        return 5.0
    return RAZA[e.raza.value]


def a_variables(e: Entrada18) -> dict[str, float]:
    v = lambda x: x.value  # noqa: E731
    fila: dict[str, float] = {"edad": grupo_edad(e.edad), "mujer": 1.0 if v(e.sexo) == "mujer" else 0.0}
    r = grupo_raza(e)
    for k in range(1, 6):
        fila[f"raza_{k}"] = NAN if math.isnan(r) else float(r == k)
    fila["imc"] = imc(e)
    pa = v(e.presion_alta)
    fila["hipertension"] = {"si": 1.0, "embarazo": 0.0, "no": 0.0, "limite": 0.0, "no_se": NAN}[pa]
    if pa == "si":
        fila["med_presion"] = SI_NO[v(e.medicamento_presion)] if e.medicamento_presion else NAN
    else:
        fila["med_presion"] = NAN if pa == "no_se" else 0.0
    col = v(e.colesterol_alto)
    fila["colesterol"] = COLESTEROL[col]
    if col == "nunca_medido":
        fila["control_colesterol"] = 5.0
    else:
        fila["control_colesterol"] = ULTIMA[v(e.ultima_medicion_colesterol)] if e.ultima_medicion_colesterol else NAN
    fila["salud_general"] = SALUD[v(e.salud_general)]
    fila["renal"] = SI_NO[v(e.enfermedad_renal)]
    fila["vacuna_neumonia"] = SI_NO[v(e.vacuna_neumonia)]
    emp = EMPLEO[v(e.situacion_laboral)]
    for k in range(1, 9):
        fila[f"empleo_{k}"] = float(emp == k)
    fila["dificultad_caminar"] = SI_NO[v(e.dificultad_caminar)]
    inf, cor = v(e.infarto), v(e.enfermedad_coronaria)       # _MICHD: si a cualquiera; no solo si ambas son no
    fila["cardiopatia"] = 1.0 if "si" in (inf, cor) else (0.0 if inf == cor == "no" else NAN)
    fila["alcohol_semana"] = TRAGOS[v(e.tragos_semana)]
    return fila


def a_dataframe(e: Entrada18, orden: list[str] = VARIABLES) -> pd.DataFrame:
    fila = a_variables(e)
    return pd.DataFrame([[fila[c] for c in orden]], columns=orden, dtype="float64")


ETIQUETAS = {
    "es": {"edad": "Edad", "sexo": "Sexo", "raza": "Origen y raza", "imc": "Índice de masa corporal",
           "hipertension": "Presión arterial alta", "med_presion": "Medicamentos para la presión",
           "colesterol": "Colesterol alto", "control_colesterol": "Última medición de colesterol",
           "salud_general": "Salud en general", "renal": "Enfermedad de los riñones",
           "vacuna_neumonia": "Vacuna contra la neumonía", "empleo": "Situación laboral",
           "dificultad_caminar": "Dificultad para caminar", "cardiopatia": "Infarto o enfermedad coronaria",
           "alcohol_semana": "Tragos de alcohol por semana"},
    "en": {"edad": "Age", "sexo": "Sex", "raza": "Ethnicity and race", "imc": "Body mass index",
           "hipertension": "High blood pressure", "med_presion": "Blood pressure medication",
           "colesterol": "High cholesterol", "control_colesterol": "Last cholesterol check",
           "salud_general": "General health", "renal": "Kidney disease", "vacuna_neumonia": "Pneumonia vaccine",
           "empleo": "Employment status", "dificultad_caminar": "Difficulty walking",
           "cardiopatia": "Heart attack or coronary disease", "alcohol_semana": "Alcoholic drinks per week"},
}
_TEXTO = {
    "es": {"si": "Sí", "no": "No", "no_se": "No sabe", "hombre": "Hombre", "mujer": "Mujer",
           "embarazo": "Solo en el embarazo", "limite": "En el límite", "nunca_medido": "Nunca medido",
           "menos_1": "Hace menos de 1 año", "de_1_a_2": "Hace 1 a 2 años", "de_2_a_5": "Hace 2 a 5 años",
           "mas_5": "Hace más de 5 años", "excelente": "Excelente", "muy_buena": "Muy buena", "buena": "Buena",
           "regular": "Regular", "mala": "Mala", "empleado": "Empleado", "independiente": "Independiente",
           "sin_trabajo_mas_1": "Sin trabajo (más de 1 año)", "sin_trabajo_menos_1": "Sin trabajo (menos de 1 año)",
           "hogar": "Labores del hogar", "estudiante": "Estudiante", "jubilado": "Jubilado",
           "no_puede_trabajar": "No puede trabajar", "ninguno": "Ninguno", "1_7": "1 a 7", "8_14": "8 a 14",
           "15_mas": "15 o más", "blanca": "Blanca", "negra": "Negra", "asiatica": "Asiática",
           "indigena": "Indígena americana", "otra": "Otra", "multirracial": "Más de una", "mestiza": "Mestiza", "hispano": "Hispano o latino",
           "anios": "años", "no_aplica": "No (sin presión alta)"},
    "en": {"si": "Yes", "no": "No", "no_se": "Don't know", "hombre": "Male", "mujer": "Female",
           "embarazo": "Only during pregnancy", "limite": "Borderline", "nunca_medido": "Never checked",
           "menos_1": "Less than 1 year ago", "de_1_a_2": "1 to 2 years ago", "de_2_a_5": "2 to 5 years ago",
           "mas_5": "More than 5 years ago", "excelente": "Excellent", "muy_buena": "Very good", "buena": "Good",
           "regular": "Fair", "mala": "Poor", "empleado": "Employed", "independiente": "Self-employed",
           "sin_trabajo_mas_1": "Out of work (1 year or more)", "sin_trabajo_menos_1": "Out of work (less than 1 year)",
           "hogar": "Homemaker", "estudiante": "Student", "jubilado": "Retired", "no_puede_trabajar": "Unable to work",
           "ninguno": "None", "1_7": "1 to 7", "8_14": "8 to 14", "15_mas": "15 or more", "blanca": "White",
           "negra": "Black", "asiatica": "Asian", "indigena": "American Indian", "otra": "Other",
           "multirracial": "More than one", "mestiza": "Mestizo (mixed)", "hispano": "Hispanic or Latino", "anios": "years",
           "no_aplica": "No (no high blood pressure)"},
}


def respuestas_legibles(e: Entrada18, idioma: str = "es") -> dict[str, str]:
    t = _TEXTO[idioma]
    tv = lambda x: t[x.value]  # noqa: E731
    dec = "," if idioma == "es" else "."
    if e.presion_alta.value == "si":
        med = tv(e.medicamento_presion) if e.medicamento_presion else t["no_se"]
    else:
        med = t["no_aplica"]
    if e.colesterol_alto.value == "nunca_medido":
        ultima = t["nunca_medido"]
    else:
        ultima = tv(e.ultima_medicion_colesterol) if e.ultima_medicion_colesterol else t["no_se"]
    cardio = t["si"] if "si" in (e.infarto.value, e.enfermedad_coronaria.value) else (
        t["no"] if e.infarto.value == e.enfermedad_coronaria.value == "no" else t["no_se"])
    return {"edad": f"{e.edad} {t['anios']}", "sexo": tv(e.sexo),
            "raza": t["hispano"] if e.hispano.value == "si" else tv(e.raza),
            "imc": f"{imc(e):.1f}".replace(".", dec), "hipertension": tv(e.presion_alta), "med_presion": med,
            "colesterol": tv(e.colesterol_alto), "control_colesterol": ultima, "salud_general": tv(e.salud_general),
            "renal": tv(e.enfermedad_renal), "vacuna_neumonia": tv(e.vacuna_neumonia),
            "empleo": tv(e.situacion_laboral), "dificultad_caminar": tv(e.dificultad_caminar), "cardiopatia": cardio,
            "alcohol_semana": tv(e.tragos_semana)}
