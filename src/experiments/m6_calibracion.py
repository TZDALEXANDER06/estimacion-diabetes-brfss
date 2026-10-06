"""M6 — Comparacion de calibracion con validacion cruzada anidada, seleccion del modelo y umbrales.

Para cada fold externo: (1) predicciones fuera de muestra internas (3 folds) sobre el entrenamiento externo;
(2) se ajusta cada calibrador con ellas; (3) se reentrena el modelo con todo el entrenamiento externo y se
calibra su prediccion sobre la validacion externa. Asi la calibracion nunca se mide con los datos que la ajustaron.

Uso:  python -m src.experiments.m6_calibracion
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import ruta, semilla
from src.data.load import cargar_desarrollo
from src.eval.calibration import METODOS
from src.eval.decision import curva_decision, sensibilidad_especificidad, umbral_alto, umbral_bajo
from src.eval.metrics import cumple_calibracion, resumen
from src.experiments.comun import mejores_parametros
from src.models.pipelines import crear_modelo
from src.models.validacion import agregar, folds
from src.utils import cronometro, guardar_tabla

MODELOS = ["logistica", "random_forest", "xgboost"]
GRUPO = "M-desplegado"


def anidada(modelo: str, X, y):
    base = crear_modelo(modelo, list(X.columns), mejores_parametros(modelo, GRUPO))
    oof = {m: np.full(len(y), np.nan) for m in METODOS}
    p0, p1 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    filas = []
    interno = StratifiedKFold(n_splits=3, shuffle=True, random_state=semilla())
    for i, (tr, va) in enumerate(folds(y)):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        p_int = cross_val_predict(clone(base), Xtr, ytr, cv=interno, method="predict_proba")[:, 1]
        p_va = clone(base).fit(Xtr, ytr).predict_proba(X.iloc[va])[:, 1]
        for nombre, clase in METODOS.items():
            cal = clase().fit(p_int, ytr.to_numpy())
            q = cal.predict(p_va)
            oof[nombre][va] = q
            if nombre == "venn_abers":
                _, p0[va], p1[va] = cal.predict_intervalo(p_va)
            filas.append({"modelo": modelo, "metodo": nombre, "fold": i, "segundos_ajuste": 0.0,
                          **resumen(y.iloc[va], q)})
    return pd.DataFrame(filas), oof, p0, p1


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - m, c + m


def main() -> None:
    X, y, w = cargar_desarrollo(GRUPO)
    oof_dir = ruta("cohorte").parent / "oof"
    resultados, oofs = [], {}
    for modelo in MODELOS:
        with cronometro(f"calibracion anidada {modelo}"):
            res, oof, p0, p1 = anidada(modelo, X, y)
        resultados.append(res)
        oofs[modelo] = (oof, p0, p1)
        pd.DataFrame({**{f"p_{k}": v for k, v in oof.items()}, "p0": p0, "p1": p1, "y": y.to_numpy()},
                     index=X.index).to_parquet(oof_dir / f"m6_{modelo}.parquet")
    tabla = agregar(pd.concat(resultados), ["modelo", "metodo"])
    tabla["cumple_calibracion"] = [cumple_calibracion(p, i) for p, i in zip(tabla["pendiente"], tabla["intercepto"])]
    guardar_tabla(tabla, "m6_calibracion")

    # Seleccion: por modelo, el metodo admitido con menor log-loss; entre modelos, mayor AP (decisiones D4 y D6)
    admitidos = tabla[tabla["cumple_calibracion"]]
    if admitidos.empty:
        raise SystemExit("Ningun modelo cumple el requisito de calibracion: revisar antes de congelar.")
    por_modelo = admitidos.sort_values("log_loss").groupby("modelo").head(1)
    elegido = por_modelo.sort_values("ap", ascending=False).iloc[0]
    modelo, metodo = elegido["modelo"], elegido["metodo"]
    oof, p0, p1 = oofs[modelo]
    p = oof[metodo]

    # Umbrales sobre predicciones fuera de muestra del desarrollo (decision D7)
    t_bajo, t_alto = umbral_bajo(y, p, 0.90), umbral_alto(y, p, 0.90)
    zona = np.where(p < t_bajo, "baja", np.where(p >= t_alto, "elevada", "no_concluyente"))
    zonas = []
    for z in ["baja", "no_concluyente", "elevada"]:
        mk = zona == z
        k, n = int(y[mk].sum()), int(mk.sum())
        lo, hi = wilson(k, n)
        zonas.append({"zona": z, "personas": n, "porcentaje": n / len(y), "prevalencia_observada": k / n,
                      "ic95_inferior": lo, "ic95_superior": hi})
    guardar_tabla(pd.DataFrame(zonas), "m6_zonas")
    guardar_tabla(curva_decision(y, p), "m6_curva_decision")

    ancho = p1 - p0
    p95_ancho = float(np.nanquantile(ancho, 0.95))
    cruza = ((p0 < t_bajo) & (p1 >= t_bajo)) | ((p0 < t_alto) & (p1 >= t_alto))

    # Anclaje de prevalencia (decision D8): ¿la media ponderada de las probabilidades reproduce la prevalencia ponderada?
    prev_pond = float(np.average(y, weights=w))
    prob_pond = float(np.average(p, weights=w))
    seleccion = {
        "grupo": GRUPO, "modelo": modelo, "metodo_calibracion": metodo,
        "metricas_cv": {k: float(elegido[k]) for k in ["ap", "auroc", "brier", "bss", "log_loss", "pendiente", "intercepto"]},
        "umbral_bajo": t_bajo, "umbral_alto": t_alto,
        "sens_espec_umbral_bajo": sensibilidad_especificidad(y, p, t_bajo),
        "sens_espec_umbral_alto": sensibilidad_especificidad(y, p, t_alto),
        "intervalo_venn_abers": {"ancho_p95": p95_ancho,
                                 "porcentaje_intervalos_que_cruzan_un_corte": float(np.nanmean(cruza))},
        "prevalencia": {"cruda": float(y.mean()), "ponderada": prev_pond,
                        "media_ponderada_de_probabilidades": prob_pond},
    }
    (ruta("reportes") / "m6_seleccion.json").write_text(json.dumps(seleccion, indent=2, ensure_ascii=False))
    print(json.dumps(seleccion, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
