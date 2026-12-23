"""M8 — Modelo de 18 preguntas para la version 2 de la aplicacion web (decision D14).

Variables elegidas en una busqueda aparte (eliminacion hacia atras por importancia por pregunta, con un maximo de
30 preguntas). Incluye preguntas de tratamiento y de control medico (medicacion para la presion, ultima medicion de
colesterol, vacuna contra la neumonia) y algunas posiblemente consecuencia de la diabetes; por eso es una version
alternativa a la del proyecto de titulacion, que solo usa factores de riesgo previos al diagnostico.

Mismo procedimiento que M7 (D12): predicciones fuera de muestra (5 folds) sobre el 100 % de BRFSS 2015 ->
calibrador de Platt, Venn-Abers y cortes (criterio D7); modelo final con el 100 %. Validacion externa con BRFSS 2025
y ajuste del intercepto (D11) con las mismas mitades A/B. Este modelo no tiene evaluacion en un conjunto de prueba
sellado de 2015: su comprobacion independiente es 2025.

Uso:  python -m src.experiments.m8_modelo_18
"""
from __future__ import annotations

import datetime as dt
import json
import platform
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import RAIZ, ruta
from src.data.build_cohort import leer_xpt
from src.eval.calibration import Platt, VennAbersCal
from src.eval.decision import sensibilidad_especificidad, umbral_alto, umbral_bajo
from src.eval.metrics import cumple_calibracion, intercepto_calibracion, resumen
from src.experiments.m6_congelar import _git_sha
from src.experiments.m7_reentrenar_100 import ANCHO_AMPLIO
from src.models.predictor import PredictorDiabetes
from src.models.preguntas18 import VARIABLES, columnas_crudas, desde_brfss
from src.models.validacion import folds
from src.utils import guardar_tabla, sha256_archivo
from src.validacion.externa_2025 import CFG
from src.validacion.recalibracion_2025 import SEMILLA, desplazar, evaluar

# Hiperparametros elegidos en la busqueda (8 configuraciones con parada temprana, validacion cruzada de 3 partes)
PARAMS = dict(max_depth=5, learning_rate=0.02, min_child_weight=3, subsample=0.7, colsample_bytree=0.8,
              reg_lambda=8, n_estimators=874)
PREGUNTAS = 18


def crear_modelo() -> Pipeline:
    return Pipeline([("modelo", XGBClassifier(**PARAMS, tree_method="hist", n_jobs=-1, random_state=SEMILLA,
                                              eval_metric="logloss"))])


def datos(anio: int):
    if anio == 2015:
        raw = leer_xpt(columnas_crudas(2015))
    else:
        cols = columnas_crudas(2025)
        raw = pd.concat([b[cols] for b in pd.read_sas(RAIZ / CFG["xpt"], format="xport", chunksize=50_000,
                                                      encoding="latin-1")], ignore_index=True)
    objetivo = raw["DIABETE3" if anio == 2015 else "DIABETE4"]
    return raw, desde_brfss(raw, anio), objetivo


def main() -> None:
    # ---- 1. entrenamiento con el 100 % de BRFSS 2015 (codigos 1 y 3)
    raw, X, cod = datos(2015)
    m = cod.isin([1, 3]).to_numpy()
    X, y, w = X[m], (cod[m] == 1).astype(int).to_numpy(), raw.loc[m, "_LLCPWT"].to_numpy()
    print(f"2015: {len(y):,} personas, prevalencia {y.mean():.3%}", flush=True)

    cruda = np.zeros(len(y))
    for tr, te in folds(y):
        cruda[te] = clone(crear_modelo()).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    calibrador, venn_abers = Platt().fit(cruda, y), VennAbersCal().fit(cruda, y)
    p = calibrador.predict(cruda)
    tb, ta = umbral_bajo(y, p, 0.90), umbral_alto(y, p, 0.90)
    met = resumen(y, p)
    met.update({"prevalencia_ponderada": float(np.average(y, weights=w)),
                "media_ponderada_probabilidades": float(np.average(p, weights=w)),
                "cumple_calibracion": bool(cumple_calibracion(met["pendiente"], met["intercepto"])),
                "sens_espec_umbral_bajo": sensibilidad_especificidad(y, p, tb),
                "sens_espec_umbral_alto": sensibilidad_especificidad(y, p, ta)})
    print("Validacion cruzada 2015:", {k: round(v, 4) for k, v in met.items() if isinstance(v, float)}, flush=True)
    modelo = crear_modelo().fit(X, y)
    a2015 = {"modelo": modelo, "calibrador": calibrador, "venn_abers": venn_abers, "variables": VARIABLES,
             "umbral_bajo": tb, "umbral_alto": ta, "ancho_intervalo_max": ANCHO_AMPLIO}

    # ---- 2. validacion externa BRFSS 2025 y ajuste del intercepto (D11)
    raw25, X25, cod25 = datos(2025)
    m25 = cod25.isin([1, 3]).to_numpy()
    y25, w25 = (cod25[m25] == 1).astype(int).to_numpy(), raw25.loc[m25, "_LLCPWT"].to_numpy()
    p25 = PredictorDiabetes(a2015).predecir(X25[m25].reset_index(drop=True))["probabilidad"].to_numpy()
    sin_ajuste = resumen(y25, p25)
    iA, iB = train_test_split(np.arange(len(y25)), test_size=0.5, stratify=y25, random_state=SEMILLA)
    delta = float(intercepto_calibracion(y25[iA], p25[iA]))
    q25 = desplazar(p25, delta)
    t25 = (umbral_bajo(y25[iA], q25[iA]), umbral_alto(y25[iA], q25[iA]))
    mitad_b = pd.DataFrame([{"variante": "sin ajuste, cortes 2015", **evaluar(y25[iB], p25[iB], w25[iB], tb, ta)},
                            {"variante": "con ajuste, cortes 2025", "delta": delta,
                             **evaluar(y25[iB], q25[iB], w25[iB], *t25)}])
    guardar_tabla(mitad_b, "m8_2025_mitad_b")
    # Gradiente de prediabetes (H4) en 2025: probabilidad media ajustada por respuesta
    p_todos = desplazar(PredictorDiabetes(a2015).predecir(X25)["probabilidad"].to_numpy(), delta)
    gradiente = {nombre: float(p_todos[(cod25 == c).to_numpy()].mean())
                 for c, nombre in [(3, "sin_diagnostico"), (4, "prediabetes"), (1, "diabetes")]}

    a2025 = {**a2015, "ajuste_intercepto": delta, "umbral_bajo": t25[0], "umbral_alto": t25[1]}
    destino15, destino25 = ruta("artefactos") / "modelo_18_preguntas.joblib", ruta("artefactos") / "modelo_18_preguntas_2025.joblib"
    joblib.dump(a2015, destino15)
    joblib.dump(a2025, destino25)

    comun = {"creado": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": _git_sha(), "decision": "D14",
             "preguntas": PREGUNTAS, "variables": VARIABLES, "hiperparametros": PARAMS, "n_entrenamiento": int(len(y)),
             "entorno": {"python": platform.python_version(),
                         **{k: metadata.version(k) for k in ["scikit-learn", "xgboost", "venn-abers", "pandas", "numpy"]}},
             "uso_contraindicado": "Diagnostico medico; decisiones clinicas; poblaciones fuera de EE. UU. sin revalidacion.",
             "advertencia": ("Incluye preguntas de tratamiento y control medico; reconoce mejor a quien ya es paciente "
                             "que a quien tiene riesgo sin diagnostico.")}
    (ruta("artefactos") / "modelo_18_preguntas.json").write_text(json.dumps(
        {**comun, "sha256": sha256_archivo(destino15), "metricas_oof_2015": met, "umbral_bajo": tb, "umbral_alto": ta},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (ruta("artefactos") / "modelo_18_preguntas_2025.json").write_text(json.dumps(
        {**comun, "sha256": sha256_archivo(destino25), "base": "modelo_18_preguntas.joblib",
         "ajuste_intercepto": delta, "umbral_bajo": t25[0], "umbral_alto": t25[1],
         "uso_previsto": "Version 2 de la aplicacion web: probabilidades ajustadas a BRFSS 2025."},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    salida = {"n_2015": int(len(y)), "metricas_oof_2015": met, "cortes_2015": [tb, ta],
              "n_2025": int(len(y25)), "metricas_2025_sin_ajuste": sin_ajuste, "delta_2025": delta,
              "cortes_2025": list(t25), "mitad_b": mitad_b.to_dict(orient="records"), "gradiente_2025": gradiente}
    (ruta("reportes") / "m8_resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False, default=float),
                                                        encoding="utf-8")
    print(json.dumps(salida, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
