"""M3 — Linea base: clasificador base y regresion logistica sobre los 4 grupos de variables.
Ademas mide el tiempo de ajuste de Random Forest y XGBoost para fijar el presupuesto de M4.

Uso:  python -m src.experiments.m3_linea_base
"""
from __future__ import annotations

import time

import pandas as pd
from sklearn.base import clone

from src.config import ruta
from src.data.load import cargar_desarrollo
from src.models.pipelines import crear_modelo
from src.models.validacion import agregar, folds, validar
from src.utils import guardar_tabla

GRUPOS = ["M-core", "M-risk", "M-clin", "M-full"]


def main() -> None:
    por_fold = []
    oof_dir = ruta("cohorte").parent / "oof"
    oof_dir.mkdir(exist_ok=True)
    for grupo in GRUPOS:
        X, y, _ = cargar_desarrollo(grupo)
        for nombre in ["dummy", "logistica"]:
            res, oof = validar(crear_modelo(nombre, list(X.columns)), X, y, {"grupo": grupo, "modelo": nombre})
            por_fold.append(res)
            pd.DataFrame({"oof": oof, "y": y.to_numpy()}, index=X.index).to_parquet(oof_dir / f"m3_{nombre}_{grupo}.parquet")
            print(f"{grupo:7s} {nombre:10s} AP={res.ap.mean():.3f} AUROC={res.auroc.mean():.3f}")
    tabla = agregar(pd.concat(por_fold), ["grupo", "modelo"])
    guardar_tabla(tabla, "m3_linea_base")

    # Tiempos de un fold para dimensionar la busqueda de hiperparametros (M4)
    tiempos = []
    for grupo in ["M-risk", "M-full"]:
        X, y, _ = cargar_desarrollo(grupo)
        tr, _ = folds(y)[0]
        for nombre in ["logistica", "random_forest", "xgboost"]:
            m = clone(crear_modelo(nombre, list(X.columns)))
            t0 = time.perf_counter()
            m.fit(X.iloc[tr], y.iloc[tr])
            tiempos.append({"grupo": grupo, "modelo": nombre, "segundos_un_ajuste": time.perf_counter() - t0})
    t = pd.DataFrame(tiempos)
    guardar_tabla(t, "m3_tiempos")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
