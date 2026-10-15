"""Actualizacion del modelo para 2025 (decision D11): ajuste del intercepto o recalibracion global.

El modelo congelado no se reentrena. Solo se suma una constante en la escala logit:
    p_2025 = sigmoide(logit(p) + delta)
El orden de riesgo (AUROC, AP) no cambia; cambia el nivel general de las probabilidades.

Para no evaluar con los mismos datos que producen el ajuste, la cohorte 2025 se divide en dos mitades
estratificadas: con la mitad A se estiman delta y los cortes, y con la mitad B se evalua.
El artefacto original (modelo_final.joblib) no se modifica; el ajustado se guarda aparte.

Uso:  python -m src.validacion.recalibracion_2025
"""
from __future__ import annotations

import datetime as dt
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ruta
from src.eval.decision import umbral_alto, umbral_bajo
from src.eval.metrics import _sigmoide, intercepto_calibracion, logit, resumen
from src.experiments.m6_calibracion import wilson
from src.models.predictor import PredictorDiabetes
from src.utils import guardar_tabla, sha256_archivo
from src.validacion.externa_2025 import CFG, cargar_2025, metricas_corte

SEMILLA, N_BOOTSTRAP = 42, 1000


def desplazar(p, delta: float) -> np.ndarray:
    return _sigmoide(logit(p) + delta)


def evaluar(y, p, w, tb: float, ta: float) -> dict:
    r = resumen(y, p)
    bajo, alto = metricas_corte(y, p, tb), metricas_corte(y, p, ta)
    return {"ap": r["ap"], "auroc": r["auroc"], "brier": r["brier"], "pendiente": r["pendiente"],
            "intercepto": r["intercepto"], "prevalencia_ponderada": float(np.average(y, weights=w)),
            "prob_media_ponderada": float(np.average(p, weights=w)),
            "corte_bajo": tb, "sensibilidad_bajo": bajo["recall"], "vpn_bajo": bajo["vpn"],
            "corte_alto": ta, "especificidad_alto": alto["especificidad"], "precision_alto": alto["precision"],
            "pct_nivel_bajo": float(np.mean(p < tb)), "pct_nivel_elevado": float(np.mean(p >= ta))}


def main() -> None:
    raw, X = cargar_2025()
    cod = raw[CFG["objetivo"]]
    m = cod.isin([1, 3]).to_numpy()
    y = (cod[m] == 1).astype(int).to_numpy()
    w = raw.loc[m, CFG["peso"]].to_numpy()
    Xm = X[m].reset_index(drop=True)

    base = PredictorDiabetes.cargar()
    a0 = base.a
    p = base.predecir(Xm)["probabilidad"].to_numpy()

    iA, iB = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEMILLA)

    # 1. Ajuste estimado solo con la mitad A (con IC 95 % por bootstrap)
    delta = float(intercepto_calibracion(y[iA], p[iA]))
    rng = np.random.default_rng(SEMILLA)
    boot = [intercepto_calibracion(y[iA][k], p[iA][k])
            for k in (rng.integers(0, len(iA), len(iA)) for _ in range(N_BOOTSTRAP))]
    ic_delta = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    pa = desplazar(p, delta)

    # 2. Cortes con el mismo criterio de D7 (sensibilidad >= 90 %, especificidad >= 90 %), derivados en A
    tb25, ta25 = umbral_bajo(y[iA], pa[iA]), umbral_alto(y[iA], pa[iA])

    # 3. Comparacion en la mitad B
    tb, ta = a0["umbral_bajo"], a0["umbral_alto"]
    variantes = {"original": (p, tb, ta), "ajustado_cortes_2015": (pa, tb, ta), "ajustado_cortes_2025": (pa, tb25, ta25)}
    comp = pd.DataFrame([{"variante": k, **evaluar(y[iB], q[iB], w[iB], b, h)} for k, (q, b, h) in variantes.items()])
    guardar_tabla(comp, "r2025_comparacion")

    # 4. Artefacto ajustado (el original queda intacto)
    a1 = {**a0, "ajuste_intercepto": delta, "umbral_bajo": tb25, "umbral_alto": ta25}
    destino = ruta("artefactos") / "modelo_final_2025.joblib"
    joblib.dump(a1, destino)
    pred = PredictorDiabetes(a1)
    rB = pred.predecir(Xm.iloc[iB])
    assert np.allclose(rB["probabilidad"].to_numpy(), pa[iB])

    zonas = []
    for z in ["bajo", "no_concluyente", "elevado"]:
        mk = (rB["nivel"] == z).to_numpy()
        lo, hi = wilson(int(y[iB][mk].sum()), int(mk.sum()))
        zonas.append({"nivel": z, "personas": int(mk.sum()), "porcentaje": float(mk.mean()),
                      "prevalencia_observada": float(y[iB][mk].mean()), "ic95_inferior": lo, "ic95_superior": hi})
    guardar_tabla(pd.DataFrame(zonas), "r2025_niveles")

    # 5. Equidad en B: intercepto por subgrupo antes y despues del ajuste
    sub = CFG["subgrupos"]
    edad = pd.cut(Xm["edad_grupo"], [0, 5, 9, 13], labels=["18-44", "45-64", "65+"]).astype(str).to_numpy()
    claves = {"sexo": np.where(Xm["sexo_mujer"] == 1, "mujer", "hombre"), "edad": edad,
              "educacion": raw.loc[m, sub["educacion"]].astype("Int64").astype(str).to_numpy(),
              "ingresos": raw.loc[m, sub["ingresos"]].astype("Int64").astype(str).to_numpy()}
    eq = []
    for dim, val in claves.items():
        val = np.asarray(val).astype(str)[iB]
        for g in sorted(set(val)):
            mk = val == g
            if g in ("9", "<NA>", "nan") or mk.sum() < 500 or len(set(y[iB][mk])) < 2:
                continue
            eq.append({"dimension": dim, "grupo": g, "n": int(mk.sum()),
                       "intercepto_original": float(intercepto_calibracion(y[iB][mk], p[iB][mk])),
                       "intercepto_ajustado": float(intercepto_calibracion(y[iB][mk], pa[iB][mk]))})
    guardar_tabla(pd.DataFrame(eq), "r2025_equidad")

    pd.DataFrame({"y": y[iB], "p_original": p[iB], "p_ajustada": pa[iB]}).to_parquet(
        ruta("cohorte").parent / "r2025_predicciones_mitad_b.parquet")

    salida = {"n_mitad_a": int(len(iA)), "n_mitad_b": int(len(iB)), "delta": delta, "delta_ic95": ic_delta,
              "factor_de_odds": float(np.exp(delta)), "umbral_bajo_2025": tb25, "umbral_alto_2025": ta25,
              "umbral_bajo_2015": tb, "umbral_alto_2015": ta}
    meta = {"creado": dt.datetime.now().isoformat(timespec="seconds"),
            "base": {"artefacto": "modelo_final.joblib",
                     "sha256": sha256_archivo(ruta("artefactos") / "modelo_final.joblib")},
            "sha256": sha256_archivo(destino), **salida,
            "metodo": "Recalibracion global (intercepto, pendiente fija en 1) con la mitad A de BRFSS 2025; "
                      "cortes rederivados con el criterio de D7 en la mitad A; evaluado en la mitad B.",
            "uso_previsto": "Version del modelo para la aplicacion web: probabilidades ajustadas a la prevalencia de 2025.",
            "decision": "D11"}
    (ruta("artefactos") / "modelo_final_2025.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (ruta("reportes") / "r2025_resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print(json.dumps(salida, indent=2, ensure_ascii=False))
    print(comp.round(4).T.to_string())


if __name__ == "__main__":
    main()
