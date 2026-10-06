"""Analisis de sensibilidad: ¿agregar ingresos y educacion corrige la subestimacion en grupos de menores recursos?
NO modifica el modelo publicado. Compara XGBoost con 12 variables frente a 12 + ingresos + educacion (14).

Uso:  python -m src.experiments.sensibilidad_socioeconomica
"""
from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd

from src.config import RAIZ, grupos, ruta, variables
from src.data.build_cohort import recodificar
from src.data.load import cargar_desarrollo
from src.eval.metrics import resumen
from src.experiments.comun import mejores_parametros
from src.models.pipelines import crear_modelo
from src.models.validacion import agregar, validar
from src.utils import guardar_tabla

G12 = grupos()["M-desplegado"]
G13 = G12 + ["educacion"]
G14 = G12 + ["educacion", "ingresos"]
MODELOS = [("12 variables (publicado)", G12), ("13 = 12 + educacion", G13), ("14 = 12 + educacion + ingresos", G14)]


def por_subgrupo(etapa, modelo, y, p, edu, ing):
    filas = []
    for dim, val in [("educacion", edu), ("ingresos", ing)]:
        for g in sorted(pd.unique(val[~pd.isna(val)])):
            mk = np.asarray(val == g)
            s = resumen(y[mk], p[mk])
            filas.append({"etapa": etapa, "modelo": modelo, "dimension": dim, "grupo": int(g), "n": int(mk.sum()),
                          "prevalencia": s["prevalencia"], "prob_media": s["prob_media"], "auroc": s["auroc"],
                          "intercepto": s["intercepto"]})
    return filas


def main() -> None:
    X, y, _ = cargar_desarrollo("M-full")
    params = mejores_parametros("xgboost", "M-risk")
    generales, sub = [], []
    for nombre, cols in MODELOS:
        r, oof = validar(crear_modelo("xgboost", cols, params), X[cols], y, {"modelo": nombre, "etapa": "desarrollo 2015"})
        generales.append(r)
        sub += por_subgrupo("desarrollo 2015", nombre, y.to_numpy(), oof, X["educacion"].to_numpy(), X["ingresos"].to_numpy())

    # Validacion externa 2025 (modelos entrenados con todo el desarrollo)
    cfg = tomllib.loads((RAIZ / "configs" / "validacion_2025.toml").read_text(encoding="utf-8"))
    origen = {**cfg["origen"], "educacion": "_EDUCAG", "ingresos": "_INCOMG1"}
    cols = [cfg["objetivo"], *origen.values()]
    raw = pd.concat([b[cols] for b in pd.read_sas(RAIZ / cfg["xpt"], format="xport", chunksize=50_000, encoding="latin-1")],
                    ignore_index=True)
    raw = raw[raw[cfg["objetivo"]].isin([1, 3])]
    reglas = variables()["features"]
    X25 = pd.DataFrame({f: recodificar(raw[o], reglas[f]) for f, o in cfg["origen"].items()})
    X25["educacion"] = recodificar(raw["_EDUCAG"], reglas["educacion"])
    # 2025 tiene 7 tramos de ingreso; 5, 6 y 7 (50 mil o mas) se unen para igualar el tramo 5 de 2015
    X25["ingresos"] = raw["_INCOMG1"].map({1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5, 7: 5}).astype(float).to_numpy()
    y25 = (raw[cfg["objetivo"]] == 1).astype(int).to_numpy()
    filas25 = []
    for nombre, c in MODELOS:
        m = crear_modelo("xgboost", c, params).fit(X[c], y)
        p25 = m.predict_proba(X25[c])[:, 1]
        filas25.append({"modelo": nombre, "etapa": "validacion 2025", **resumen(y25, p25)})
        sub += por_subgrupo("validacion 2025", nombre, y25, p25, X25["educacion"].to_numpy(), X25["ingresos"].to_numpy())

    g = agregar(pd.concat(generales), ["etapa", "modelo"])
    tabla = pd.concat([g, pd.DataFrame(filas25)], ignore_index=True)
    guardar_tabla(tabla, "sensibilidad_socioeconomica_general")
    s = pd.DataFrame(sub)
    guardar_tabla(s, "sensibilidad_socioeconomica_subgrupos")
    pd.set_option("display.width", 220)
    print(tabla[["etapa", "modelo", "ap", "auroc", "brier", "pendiente", "intercepto"]].round(4).to_string(index=False))
    print(s.pivot_table(index=["etapa", "dimension", "grupo"], columns="modelo", values="intercepto").round(3).to_string())


if __name__ == "__main__":
    main()
