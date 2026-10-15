"""Evaluacion final del modelo CONGELADO en el conjunto de prueba sellado de BRFSS 2015 (85/15).
Se ejecuta UNA sola vez: si el registro de acceso ya tiene una apertura, el script se niega a correr.
Las predicciones quedan guardadas para que el notebook no vuelva a abrir el conjunto de prueba.

Uso:  python -m src.validacion.prueba_2015
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ruta
from src.data.load import cargar_prediabetes, cargar_prueba
from src.eval.decision import beneficio_neto, curva_decision
from src.eval.metrics import cumple_calibracion, resumen
from src.experiments.m6_calibracion import wilson
from src.models.predictor import PredictorDiabetes
from src.utils import guardar_tabla
from src.validacion.externa_2025 import metricas_corte

SEMILLA, N_BOOTSTRAP = 42, 1000
METRICAS_IC = ["ap", "auroc", "brier", "pendiente", "intercepto"]


def bootstrap(y, p, n: int = N_BOOTSTRAP, semilla: int = SEMILLA) -> pd.DataFrame:
    """IC 95 % por remuestreo con reemplazo (percentiles 2,5 y 97,5)."""
    rng = np.random.default_rng(semilla)
    filas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        r = resumen(y[i], p[i])
        filas.append({m: r[m] for m in METRICAS_IC})
    b = pd.DataFrame(filas)
    return pd.DataFrame({"metrica": METRICAS_IC, "ic95_inferior": b.quantile(0.025).values,
                         "ic95_superior": b.quantile(0.975).values})


def main() -> None:
    registro = ruta("registro_prueba")
    if registro.exists() and registro.read_text(encoding="utf-8").strip():
        raise PermissionError(f"El conjunto de prueba ya fue abierto (ver {registro}). No se repite la evaluacion.")

    pred = PredictorDiabetes.cargar()
    X, y, w = cargar_prueba("M-full", confirmo_apertura_unica=True,
                            motivo="Evaluacion final unica del modelo congelado M-desplegado (13 variables)")
    y = y.to_numpy()
    r = pred.predecir(X)
    p = r["probabilidad"].to_numpy()
    a = pred.a

    # 1. Rendimiento global con IC 95 %
    res = resumen(y, p)
    res.update({"prevalencia_ponderada": float(np.average(y, weights=w)),
                "media_ponderada_probabilidades": float(np.average(p, weights=w)),
                "cumple_calibracion": bool(cumple_calibracion(res["pendiente"], res["intercepto"]))})
    ic = bootstrap(y, p)
    ic.insert(1, "valor", [res[m] for m in METRICAS_IC])
    guardar_tabla(ic, "prueba_2015_metricas_ic95")

    # 2. Cortes fijados en desarrollo
    cortes = {nombre: {"umbral": t, **metricas_corte(y, p, t)}
              for nombre, t in [("bajo", a["umbral_bajo"]), ("alto", a["umbral_alto"])]}

    # 3. Niveles de resultado
    zonas = []
    for z in ["bajo", "no_concluyente", "elevado"]:
        mk = (r["nivel"] == z).to_numpy()
        lo, hi = wilson(int(y[mk].sum()), int(mk.sum()))
        zonas.append({"nivel": z, "personas": int(mk.sum()), "porcentaje": float(mk.mean()),
                      "prevalencia_observada": float(y[mk].mean()), "ic95_inferior": lo, "ic95_superior": hi})
    guardar_tabla(pd.DataFrame(zonas), "prueba_2015_niveles")

    # 4. Beneficio neto
    guardar_tabla(curva_decision(y, p), "prueba_2015_curva_decision")
    prev = y.mean()
    bn = {nombre: {"modelo": beneficio_neto(y, p, t), "examinar_a_todos": prev - (1 - prev) * t / (1 - t)}
          for nombre, t in [("bajo", a["umbral_bajo"]), ("alto", a["umbral_alto"])]}

    # 5. H4 en 2015: el grupo de prediabetes (nunca usado) debe quedar entre los dos grupos de prueba
    Xpre, _ = cargar_prediabetes("M-desplegado")
    sonda = {"sin_diagnostico": float(p[y == 0].mean()),
             "prediabetes": float(pred.predecir(Xpre)["probabilidad"].mean()),
             "diabetes": float(p[y == 1].mean())}

    # 6. Equidad por subgrupos
    edad = pd.cut(X["edad_grupo"], [0, 5, 9, 13], labels=["18-44", "45-64", "65+"]).astype(str)
    claves = {"sexo": np.where(X["sexo_mujer"] == 1, "mujer", "hombre"), "edad": edad.to_numpy(),
              "educacion": X["educacion"].astype("Int64").astype(str).to_numpy(),
              "ingresos": X["ingresos"].astype("Int64").astype(str).to_numpy()}
    eq = []
    for dim, val in claves.items():
        val = np.asarray(val).astype(str)
        for g in sorted(set(val)):
            mk = val == g
            if g in ("<NA>", "nan") or mk.sum() < 500 or len(set(y[mk])) < 2:
                continue
            s = resumen(y[mk], p[mk])
            eq.append({"dimension": dim, "grupo": g, "n": int(mk.sum()), "prevalencia": s["prevalencia"],
                       "prob_media": s["prob_media"], "ap": s["ap"], "auroc": s["auroc"],
                       "pendiente": s["pendiente"], "intercepto": s["intercepto"]})
    guardar_tabla(pd.DataFrame(eq), "prueba_2015_equidad")

    # 7. Comparacion: validacion cruzada, prueba 2015 y BRFSS 2025
    cv = json.loads((ruta("reportes") / "m6_seleccion.json").read_text(encoding="utf-8"))["metricas_cv"]
    v25 = json.loads((ruta("reportes") / "v2025_resultados.json").read_text(encoding="utf-8"))["metricas"]
    comp = pd.DataFrame({"metrica": ["ap", "auroc", "brier", "pendiente", "intercepto"]})
    for nombre, fuente in [("desarrollo_cv", cv), ("prueba_2015", res), ("externa_2025", v25)]:
        comp[nombre] = [fuente[m] for m in comp.metrica]
    guardar_tabla(comp, "prueba_2015_comparacion")

    pd.DataFrame({"y": y, "p": p, "peso": w.to_numpy(), "nivel": r["nivel"].to_numpy(),
                  **{k: np.asarray(v).astype(str) for k, v in claves.items()}},
                 index=X.index).to_parquet(ruta("cohorte").parent / "prueba_2015_predicciones.parquet")

    salida = {"n": int(len(y)), "positivos": int(y.sum()), "metricas": res,
              "ic95": ic.set_index("metrica")[["ic95_inferior", "ic95_superior"]].to_dict("index"),
              "cortes": cortes, "beneficio_neto": bn, "sonda_prediabetes": sonda,
              "h4_se_cumple": sonda["sin_diagnostico"] < sonda["prediabetes"] < sonda["diabetes"]}
    (ruta("reportes") / "prueba_2015_resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
