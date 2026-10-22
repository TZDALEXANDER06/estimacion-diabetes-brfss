"""M7 — Reentrenamiento final con el 100 % de BRFSS 2015 (desarrollo + prueba), decision D12.

La seleccion (modelo, variables, hiperparametros, metodo de calibracion y criterio de cortes) ya se cerro y se
evaluo una sola vez en el conjunto de prueba. Aqui se repite EXACTAMENTE el mismo procedimiento de m6_congelar
sobre todos los datos, para no desperdiciar el 15 % reservado:
  1. predicciones fuera de muestra (5 folds) -> calibrador de Platt, Venn-Abers, cortes (criterio D7) y metricas;
  2. modelo final ajustado con el 100 %.
Como ya no queda un conjunto de prueba de 2015 sin usar, la comprobacion independiente es BRFSS 2025: se evalua el
modelo tal cual y se repite el ajuste del intercepto (D11) con las mismas mitades A/B, comparando con el modelo
anterior (85 %) en la misma mitad B. Los artefactos anteriores no se modifican.

Uso:  python -m src.experiments.m7_reentrenar_100
"""
from __future__ import annotations

import datetime as dt
import json
import platform
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, train_test_split

from src.config import ruta
from src.data.load import cargar_desarrollo, cargar_prueba
from src.eval.calibration import METODOS, VennAbersCal
from src.eval.decision import sensibilidad_especificidad, umbral_alto, umbral_bajo
from src.eval.metrics import cumple_calibracion, intercepto_calibracion, resumen
from src.experiments.comun import mejores_parametros
from src.experiments.m6_congelar import _git_sha
from src.models.pipelines import crear_modelo
from src.models.predictor import PredictorDiabetes
from src.models.validacion import folds
from src.utils import guardar_tabla, sha256_archivo
from src.validacion.externa_2025 import CFG, cargar_2025
from src.validacion.recalibracion_2025 import SEMILLA, desplazar, evaluar

# Decision D13: un intervalo Venn-Abers es "amplio" si mide mas de 5 puntos porcentuales. El criterio anterior
# (percentil 95 de los anchos) marcaba como no concluyente a 1 de cada 3 personas con probabilidad > 50 %, cuyos
# intervalos miden solo 0,1-0,2 puntos. La regla de "el intervalo cruza un corte" no cambia.
ANCHO_AMPLIO = 0.05


def entrenar_100(sel: dict):
    Xd, yd, wd = cargar_desarrollo(sel["grupo"])
    Xp, yp, wp = cargar_prueba(sel["grupo"], confirmo_apertura_unica=True,
                               motivo="Reentrenamiento final con el 100 % (D12/D13); la evaluacion unica ya se hizo")
    X, y, w = pd.concat([Xd, Xp]), pd.concat([yd, yp]), pd.concat([wd, wp])
    params = mejores_parametros(sel["modelo"], sel["grupo"])
    base = crear_modelo(sel["modelo"], list(X.columns), params)
    cruda_oof = cross_val_predict(base, X, y, cv=folds(y), method="predict_proba")[:, 1]
    calibrador = METODOS[sel["metodo_calibracion"]]().fit(cruda_oof, y.to_numpy())
    venn_abers = VennAbersCal().fit(cruda_oof, y.to_numpy())
    p = calibrador.predict(cruda_oof)
    _, p0, p1 = venn_abers.predict_intervalo(cruda_oof)
    tb, ta = umbral_bajo(y, p, 0.90), umbral_alto(y, p, 0.90)
    modelo = crear_modelo(sel["modelo"], list(X.columns), params).fit(X, y)
    artefacto = {"modelo": modelo, "calibrador": calibrador, "venn_abers": venn_abers, "variables": list(X.columns),
                 "umbral_bajo": tb, "umbral_alto": ta, "ancho_intervalo_max": ANCHO_AMPLIO}
    metricas = resumen(y, p)
    metricas.update({"prevalencia_ponderada": float(np.average(y, weights=w)),
                     "media_ponderada_probabilidades": float(np.average(p, weights=w)),
                     "cumple_calibracion": bool(cumple_calibracion(metricas["pendiente"], metricas["intercepto"])),
                     "sens_espec_umbral_bajo": sensibilidad_especificidad(y, p, tb),
                     "sens_espec_umbral_alto": sensibilidad_especificidad(y, p, ta)})
    return artefacto, metricas, params, len(y)


def validar_2025(a100: dict, a85: dict) -> dict:
    raw, X = cargar_2025()
    cod = raw[CFG["objetivo"]]
    m = cod.isin([1, 3]).to_numpy()
    y = (cod[m] == 1).astype(int).to_numpy()
    w = raw.loc[m, CFG["peso"]].to_numpy()
    Xm = X[m].reset_index(drop=True)
    p100 = PredictorDiabetes(a100).predecir(Xm)["probabilidad"].to_numpy()
    p85 = PredictorDiabetes(a85).predecir(Xm)["probabilidad"].to_numpy()
    sin_ajuste = resumen(y, p100)

    # Ajuste del intercepto (D11) con las mismas mitades A/B que el modelo anterior
    iA, iB = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEMILLA)
    d100, d85 = float(intercepto_calibracion(y[iA], p100[iA])), float(intercepto_calibracion(y[iA], p85[iA]))
    q100, q85 = desplazar(p100, d100), desplazar(p85, d85)
    t100 = (umbral_bajo(y[iA], q100[iA]), umbral_alto(y[iA], q100[iA]))
    t85 = (umbral_bajo(y[iA], q85[iA]), umbral_alto(y[iA], q85[iA]))
    comp = pd.DataFrame([{"modelo": "85 % (anterior)", "delta": d85, **evaluar(y[iB], q85[iB], w[iB], *t85)},
                         {"modelo": "100 % (nuevo)", "delta": d100, **evaluar(y[iB], q100[iB], w[iB], *t100)}])
    guardar_tabla(comp, "m7_comparacion_2025_mitad_b")
    a100_2025 = {**a100, "ajuste_intercepto": d100, "umbral_bajo": t100[0], "umbral_alto": t100[1]}
    return {"a100_2025": a100_2025, "sin_ajuste_2025": sin_ajuste, "delta": d100, "cortes_2025": t100,
            "comparacion": comp}


def main() -> None:
    sel = json.loads((ruta("reportes") / "m6_seleccion.json").read_text(encoding="utf-8"))
    a85 = joblib.load(ruta("artefactos") / "modelo_final.joblib")
    a100, met, params, n = entrenar_100(sel)
    destino = ruta("artefactos") / "modelo_final_100.joblib"
    joblib.dump(a100, destino)

    v = validar_2025(a100, a85)
    destino_2025 = ruta("artefactos") / "modelo_final_100_2025.joblib"
    joblib.dump(v["a100_2025"], destino_2025)

    comun = {"creado": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": _git_sha(), "decision": "D12",
             "seleccion_heredada": {k: sel[k] for k in ["grupo", "modelo", "metodo_calibracion"]},
             "hiperparametros": params, "variables": a100["variables"], "n_entrenamiento": n,
             "entorno": {"python": platform.python_version(),
                         **{p: metadata.version(p) for p in ["scikit-learn", "xgboost", "venn-abers", "pandas", "numpy"]}},
             "uso_contraindicado": "Diagnostico medico; decisiones clinicas; poblaciones fuera de EE. UU. sin revalidacion."}
    meta100 = {**comun, "sha256": sha256_archivo(destino), "metricas_oof_100": met,
               "umbral_bajo": a100["umbral_bajo"], "umbral_alto": a100["umbral_alto"],
               "estado": "Entrenado con el 100 % de BRFSS 2015 despues de la evaluacion unica en el conjunto de prueba."}
    (ruta("artefactos") / "modelo_final_100.json").write_text(json.dumps(meta100, indent=2, ensure_ascii=False))
    meta2025 = {**comun, "sha256": sha256_archivo(destino_2025),
                "base": {"artefacto": "modelo_final_100.joblib", "sha256": meta100["sha256"]},
                "ajuste_intercepto": v["delta"], "umbral_bajo": v["cortes_2025"][0], "umbral_alto": v["cortes_2025"][1],
                "uso_previsto": "Version para la aplicacion web: modelo del 100 % con probabilidades ajustadas a 2025."}
    (ruta("artefactos") / "modelo_final_100_2025.json").write_text(json.dumps(meta2025, indent=2, ensure_ascii=False))

    salida = {"n_entrenamiento": n, "metricas_oof_100": met, "cortes_2015": [a100["umbral_bajo"], a100["umbral_alto"]],
              "metricas_2025_sin_ajuste": v["sin_ajuste_2025"], "delta_2025": v["delta"],
              "cortes_2025": list(v["cortes_2025"])}
    (ruta("reportes") / "m7_resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(salida, indent=2, ensure_ascii=False, default=float))
    print(v["comparacion"].round(4).T.to_string())


if __name__ == "__main__":
    main()
