"""Las 36 variables candidatas (42 preguntas) de la version final, construidas desde el archivo original BRFSS 2015.

Es el punto de partida de la eliminacion hacia atras que llevo al modelo de 18 preguntas (decision D14). La
recodificacion es la misma que uso esa busqueda. Guarda una tabla con las personas elegibles (codigos 1, 3 y 4), su
particion sellada y las 36 variables, para que el cuaderno pueda explorarlas sin volver a leer el XPT.

Uso:  python -m src.data.variables36
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ruta
from src.data.build_cohort import leer_xpt
from src.data.load import _datos

COLUMNAS = ["DIABETE3", "_AGEG5YR", "SEX", "_RACEGR3", "EDUCA", "INCOME2", "_BMI5", "_RFHYPE5", "BPHIGH4", "BPMEDS",
            "TOLDHI2", "BLOODCHO", "CHOLCHK", "_SMOKER3", "_RFDRHV5", "_TOTINDA", "_MICHD", "GENHLTH", "PHYSHLTH",
            "MENTHLTH", "POORHLTH", "CHECKUP1", "PERSDOC2", "EMPLOY1", "CVDSTRK3", "HAVARTH3", "ADDEPEV2", "CHCCOPD1",
            "ASTHMA3", "CHCOCNCR", "CHCKIDNY", "BLIND", "DIFFWALK", "QLACTLM2", "USEEQUIP", "HLTHPLN1", "MEDCOST",
            "FLUSHOT6", "PNEUVAC3", "_LLCPWT"]

# variable -> (preguntas del cuestionario que necesita, variable del archivo, que mide)
DEFINICION = {
    "edad": ("AGE", "_AGEG5YR", "Edad en 13 tramos de cinco años"),
    "sexo": ("SEX", "SEX", "Sexo"),
    "raza": ("HISPANC3, MRACE1", "_RACEGR3", "Origen hispano y raza (5 grupos)"),
    "educacion": ("EDUCA", "EDUCA", "Nivel educativo (6 niveles)"),
    "ingresos": ("INCOME2", "INCOME2", "Ingresos del hogar (8 tramos)"),
    "imc": ("WEIGHT2, HEIGHT3", "_BMI5", "Índice de masa corporal"),
    "hipertension": ("BPHIGH4", "_RFHYPE5", "Presión arterial alta diagnosticada"),
    "med_presion": ("BPHIGH4, BPMEDS", "BPMEDS", "Toma medicamentos para la presión"),
    "colesterol": ("BLOODCHO, TOLDHI2", "TOLDHI2", "Colesterol alto diagnosticado"),
    "control_colesterol": ("BLOODCHO, CHOLCHK", "CHOLCHK", "Tiempo desde la última medición del colesterol"),
    "tabaquismo": ("SMOKE100, SMOKDAY2", "_SMOKER3", "Condición de fumador"),
    "alcohol": ("ALCDAY5, AVEDRNK2", "_RFDRHV5", "Consumo elevado de alcohol"),
    "actividad": ("EXERANY2", "_TOTINDA", "Actividad física en el último mes"),
    "cardiopatia": ("CVDINFR4, CVDCRHD4", "_MICHD", "Infarto o enfermedad coronaria"),
    "salud_general": ("GENHLTH", "GENHLTH", "Salud general percibida"),
    "dias_fisica": ("PHYSHLTH", "PHYSHLTH", "Días de mala salud física (último mes)"),
    "dias_mental": ("MENTHLTH", "MENTHLTH", "Días de mala salud mental (último mes)"),
    "dias_impedido": ("POORHLTH", "POORHLTH", "Días en que la salud impidió actividades"),
    "chequeo": ("CHECKUP1", "CHECKUP1", "Tiempo desde el último chequeo médico"),
    "medico_cabecera": ("PERSDOC2", "PERSDOC2", "Tiene médico de cabecera"),
    "empleo": ("EMPLOY1", "EMPLOY1", "Situación laboral (8 categorías)"),
    "acv": ("CVDSTRK3", "CVDSTRK3", "Accidente cerebrovascular"),
    "artritis": ("HAVARTH3", "HAVARTH3", "Artritis"),
    "depresion": ("ADDEPEV2", "ADDEPEV2", "Trastorno depresivo"),
    "epoc": ("CHCCOPD1", "CHCCOPD1", "EPOC, enfisema o bronquitis crónica"),
    "asma": ("ASTHMA3", "ASTHMA3", "Asma"),
    "cancer": ("CHCOCNCR", "CHCOCNCR", "Cáncer (no de piel)"),
    "renal": ("CHCKIDNY", "CHCKIDNY", "Enfermedad renal"),
    "ceguera": ("BLIND", "BLIND", "Ceguera o dificultad grave para ver"),
    "dificultad_caminar": ("DIFFWALK", "DIFFWALK", "Dificultad para caminar o subir escaleras"),
    "limitacion": ("QLACTLM2", "QLACTLM2", "Limitación de actividades por salud"),
    "equipo_especial": ("USEEQUIP", "USEEQUIP", "Usa equipo especial (bastón, silla de ruedas)"),
    "seguro": ("HLTHPLN1", "HLTHPLN1", "Tiene seguro de salud"),
    "barrera_costo": ("MEDCOST", "MEDCOST", "No fue al médico por el costo"),
    "vacuna_gripe": ("FLUSHOT6", "FLUSHOT6", "Vacuna contra la gripe (último año)"),
    "vacuna_neumonia": ("PNEUVAC3", "PNEUVAC3", "Vacuna contra la neumonía"),
}
UNA = {"acv": "CVDSTRK3", "artritis": "HAVARTH3", "depresion": "ADDEPEV2", "epoc": "CHCCOPD1", "asma": "ASTHMA3",
       "cancer": "CHCOCNCR", "renal": "CHCKIDNY", "ceguera": "BLIND", "dificultad_caminar": "DIFFWALK",
       "limitacion": "QLACTLM2", "equipo_especial": "USEEQUIP", "seguro": "HLTHPLN1", "barrera_costo": "MEDCOST",
       "vacuna_gripe": "FLUSHOT6", "vacuna_neumonia": "PNEUVAC3"}


def construir(d: pd.DataFrame) -> pd.DataFrame:
    si_no = lambda s: s.map({1.0: 1.0, 2.0: 0.0})                       # noqa: E731
    val = lambda s, c: s.where(s.isin([float(x) for x in c]))            # noqa: E731
    dias = lambda s: val(s, list(range(1, 31)) + [88]).replace(88.0, 0.0)  # noqa: E731
    X = pd.DataFrame(index=d.index)
    X["edad"] = val(d["_AGEG5YR"], range(1, 14))
    X["sexo"] = d["SEX"].map({1.0: 0.0, 2.0: 1.0})                        # 1 = mujer
    X["raza"] = val(d["_RACEGR3"], range(1, 6))
    X["educacion"] = val(d["EDUCA"], range(1, 7))
    X["ingresos"] = val(d["INCOME2"], range(1, 9))
    X["imc"] = d["_BMI5"].where(d["_BMI5"] < 9999) / 100
    X["hipertension"] = d["_RFHYPE5"].map({1.0: 0.0, 2.0: 1.0})
    X["med_presion"] = si_no(d["BPMEDS"]).where(d["BPHIGH4"] == 1, 0.0).where(d["BPHIGH4"].isin([1, 2, 3, 4]))
    X["colesterol"] = si_no(d["TOLDHI2"])
    X["control_colesterol"] = val(d["CHOLCHK"], [1, 2, 3, 4]).where(d["BLOODCHO"] != 2, 5.0)
    X["tabaquismo"] = val(d["_SMOKER3"], [1, 2, 3, 4])
    X["alcohol"] = d["_RFDRHV5"].map({1.0: 0.0, 2.0: 1.0})
    X["actividad"] = d["_TOTINDA"].map({1.0: 1.0, 2.0: 0.0})
    X["cardiopatia"] = si_no(d["_MICHD"])
    X["salud_general"] = val(d["GENHLTH"], range(1, 6))
    X["dias_fisica"], X["dias_mental"] = dias(d["PHYSHLTH"]), dias(d["MENTHLTH"])
    X["dias_impedido"] = dias(d["POORHLTH"]).where(~((d["PHYSHLTH"] == 88) & (d["MENTHLTH"] == 88)), 0.0)
    X["chequeo"] = val(d["CHECKUP1"], [1, 2, 3, 4, 8]).replace(8.0, 5.0)
    X["medico_cabecera"] = d["PERSDOC2"].map({1.0: 1.0, 2.0: 1.0, 3.0: 0.0})
    X["empleo"] = val(d["EMPLOY1"], range(1, 9))
    for n, c in UNA.items():
        X[n] = si_no(d[c])
    return X[list(DEFINICION)]


def main() -> None:
    raw = leer_xpt(COLUMNAS)
    part = _datos()[["conjunto"]]
    d = raw.join(part, how="inner")
    X = construir(d)
    X.insert(0, "diabetes_declarada", d["DIABETE3"].map({1.0: 1.0, 3.0: 0.0}))
    X.insert(1, "conjunto", d["conjunto"])
    X.insert(2, "peso", d["_LLCPWT"])
    destino = ruta("cohorte").parent / "variables36.parquet"
    X.to_parquet(destino)
    print(f"Guardado {destino}: {len(X):,} personas, {len(DEFINICION)} variables")


if __name__ == "__main__":
    main()
