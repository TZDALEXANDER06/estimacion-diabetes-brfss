"""M9 — Evaluacion completa del modelo de 18 preguntas (decision D14) con el mismo protocolo de la version 1.

1. Desarrollo (85 %): comparacion de regresion logistica, Random Forest y XGBoost con las 15 variables,
   calibracion con validacion cruzada anidada (sin calibrar, Platt, isotonica, Venn-Abers), cortes,
   experimento de balanceo, curva de decision e intervalos de Venn-Abers.
2. Modelo congelado con el desarrollo y evaluacion UNICA en el conjunto de prueba sellado (15 %). La busqueda de
   preguntas y de hiperparametros se hizo solo con el desarrollo, por lo que la prueba no intervino en el diseno.
3. Prediabetes 2015 (H4), equidad por subgrupos, curvas de calibracion e importancia SHAP del modelo final.
4. BRFSS 2025: modelo congelado y modelo final (100 %), equidad tras el ajuste del intercepto (mitad B).

Uso:  python -m src.experiments.m9_evaluacion_18
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ruta, semilla
from src.data.load import _datos, cargar_prueba
from src.eval.calibration import METODOS, Platt, VennAbersCal
from src.eval.decision import beneficio_neto, curva_decision, umbral_alto, umbral_bajo
from src.eval.metrics import cumple_calibracion, intercepto_calibracion, resumen
from src.experiments.m6_calibracion import wilson
from src.experiments.m7_reentrenar_100 import ANCHO_AMPLIO
from src.experiments.m8_modelo_18 import PARAMS, crear_modelo, datos
from src.models.predictor import PredictorDiabetes
from src.models.preguntas18 import VARIABLES
from src.models.validacion import folds
from src.utils import guardar_tabla as _guardar_tabla
from src.validacion.externa_2025 import CFG, metricas_corte
from src.validacion.prueba_2015 import bootstrap
from src.validacion.recalibracion_2025 import desplazar

RAPIDO = os.environ.get("M9_RAPIDO") == "1"   # prueba corta: submuestra y salidas fuera del repositorio
REP = Path(os.environ["M9_SALIDA"]) if RAPIDO else ruta("reportes")
ART = REP if RAPIDO else ruta("artefactos")
SALIDA: dict = {}
BINARIAS = ["mujer", "hipertension", "med_presion", "renal", "vacuna_neumonia", "dificultad_caminar", "cardiopatia"]
GRUPOS_VAR = {"edad": ["edad"], "sexo": ["mujer"], "raza": [f"raza_{k}" for k in range(1, 6)], "imc": ["imc"],
              "hipertension": ["hipertension"], "med_presion": ["med_presion"], "colesterol": ["colesterol"],
              "control_colesterol": ["control_colesterol"], "salud_general": ["salud_general"], "renal": ["renal"],
              "vacuna_neumonia": ["vacuna_neumonia"], "empleo": [f"empleo_{k}" for k in range(1, 9)],
              "dificultad_caminar": ["dificultad_caminar"], "cardiopatia": ["cardiopatia"],
              "alcohol_semana": ["alcohol_semana"]}


def guardar_tabla(df: pd.DataFrame, nombre: str) -> None:
    if RAPIDO:
        df.to_csv(REP / f"{nombre}.csv", index=False)
    else:
        _guardar_tabla(df, nombre)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def guardar() -> None:
    (REP / "m9_resultados.json").write_text(json.dumps(SALIDA, indent=2, ensure_ascii=False, default=float),
                                            encoding="utf-8")


def modelos() -> dict:
    return {
        "dummy": Pipeline([("modelo", DummyClassifier(strategy="prior"))]),
        "logistica": Pipeline([("imputar", SimpleImputer(strategy="median", add_indicator=True)),
                               ("escalar", StandardScaler()), ("modelo", LogisticRegression(C=1.0, max_iter=3000))]),
        "random_forest": Pipeline([("modelo", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                     max_features="sqrt", n_jobs=-1,
                                                                     random_state=semilla()))]),
        "xgboost": crear_modelo(),
    }


def rf_sin_faltantes(base):
    """Random Forest con imputacion por mediana (el manejo nativo de faltantes de scikit-learn es parcial)."""
    return Pipeline([("imputar", SimpleImputer(strategy="median")), *base.steps])


def subgrupos(X: pd.DataFrame, educ, ingr) -> dict:
    edad = pd.cut(X["edad"], [0, 5, 9, 13], labels=["18-44", "45-64", "65+"]).astype(str).to_numpy()
    return {"sexo": np.where(X["mujer"] == 1, "mujer", "hombre"), "edad": edad,
            "educacion": pd.Series(educ).astype("Int64").astype(str).to_numpy(),
            "ingresos": pd.Series(ingr).astype("Int64").astype(str).to_numpy()}


def equidad(y, p, claves: dict, extra: dict | None = None) -> list[dict]:
    filas = []
    for dim, val in claves.items():
        val = np.asarray(val).astype(str)
        for g in sorted(set(val)):
            mk = val == g
            if g in ("9", "<NA>", "nan") or mk.sum() < 500 or len(set(y[mk])) < 2:
                continue
            s = resumen(y[mk], p[mk])
            fila = {"dimension": dim, "grupo": g, "n": int(mk.sum()), "prevalencia": s["prevalencia"],
                    "prob_media": s["prob_media"], "auroc": s["auroc"], "intercepto": s["intercepto"]}
            for k, q in (extra or {}).items():
                fila[k] = float(intercepto_calibracion(y[mk], q[mk]))
            filas.append(fila)
    return filas


def curva_calibracion(y, p, nombre: str) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["decil"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop")
    g = d.groupby("decil").agg(prob_media=("p", "mean"), observado=("y", "mean"), n=("y", "size")).reset_index()
    g.insert(0, "conjunto", nombre)
    return g


def niveles(y, nivel) -> list[dict]:
    filas = []
    for z in ["bajo", "no_concluyente", "elevado"]:
        mk = np.asarray(nivel) == z
        lo, hi = wilson(int(y[mk].sum()), int(mk.sum()))
        filas.append({"nivel": z, "personas": int(mk.sum()), "porcentaje": float(mk.mean()),
                      "prevalencia_observada": float(y[mk].mean()), "ic95_inferior": lo, "ic95_superior": hi})
    return filas


def main() -> None:
    # ---------------- datos 2015 con particiones selladas
    raw, X_all, cod = datos(2015)
    part = _datos()[["conjunto", "educacion", "ingresos"]]
    X_all = X_all.join(part, how="inner")
    des = X_all[X_all["conjunto"] == "desarrollo"]
    if RAPIDO:
        des = des.sample(15_000, random_state=0)
    pre = X_all[X_all["conjunto"] == "prediabetes"]
    Xd, yd = des[VARIABLES], (cod.loc[des.index] == 1).astype(int).to_numpy()
    wd = raw.loc[des.index, "_LLCPWT"].to_numpy()
    log(f"desarrollo {len(yd):,} (prevalencia {yd.mean():.4f}); prediabetes {len(pre):,}")
    SALIDA["n_desarrollo"] = int(len(yd))

    # ---------------- 1. comparacion con calibracion anidada
    interno = StratifiedKFold(n_splits=3, shuffle=True, random_state=semilla())
    ff = folds(yd)
    filas, oofs = [], {}
    for nombre, base in modelos().items():
        if nombre == "random_forest":
            base = rf_sin_faltantes(base)
        t0 = time.perf_counter()
        oof = {m: np.full(len(yd), np.nan) for m in METODOS}
        p0, p1 = np.full(len(yd), np.nan), np.full(len(yd), np.nan)
        for i, (tr, va) in enumerate(ff):
            Xtr, ytr = Xd.iloc[tr], yd[tr]
            p_va = clone(base).fit(Xtr, ytr).predict_proba(Xd.iloc[va])[:, 1]
            if nombre == "dummy":
                oof["sin_calibrar"][va] = p_va
                filas.append({"modelo": nombre, "metodo": "sin_calibrar", "fold": i, **resumen(yd[va], p_va)})
                continue
            p_int = cross_val_predict(clone(base), Xtr, ytr, cv=interno, method="predict_proba")[:, 1]
            for metodo, clase in METODOS.items():
                cal = clase().fit(p_int, ytr)
                q = cal.predict(p_va)
                oof[metodo][va] = q
                if metodo == "venn_abers":
                    _, p0[va], p1[va] = cal.predict_intervalo(p_va)
                filas.append({"modelo": nombre, "metodo": metodo, "fold": i, **resumen(yd[va], q)})
        oofs[nombre] = (oof, p0, p1)
        log(f"{nombre}: {time.perf_counter() - t0:.0f} s")
        por_fold = pd.DataFrame(filas)
        guardar_tabla(por_fold, "m9_comparacion_por_fold")

    por_fold = pd.DataFrame(filas)
    met = ["ap", "auroc", "brier", "bss", "log_loss", "pendiente", "intercepto", "prob_media"]
    g = por_fold.groupby(["modelo", "metodo"], sort=False)[met]
    tabla = g.mean().join(g.std().add_suffix("_de")).reset_index()
    # Metricas sobre las predicciones fuera de muestra juntas (una sola medicion)
    pooled = []
    for nombre, (oof, _, _) in oofs.items():
        for metodo, q in oof.items():
            if not np.isnan(q).any():
                pooled.append({"modelo": nombre, "metodo": metodo, **resumen(yd, q)})
    pooled = pd.DataFrame(pooled)
    pooled["cumple_calibracion"] = [cumple_calibracion(a, b) for a, b in zip(pooled.pendiente, pooled.intercepto)]
    guardar_tabla(tabla, "m9_comparacion")
    guardar_tabla(pooled, "m9_comparacion_pooled")

    # Cortes de cada modelo (Platt) sobre sus predicciones fuera de muestra
    cortes = []
    for nombre in ["logistica", "random_forest", "xgboost"]:
        q = oofs[nombre][0]["platt"]
        tb, ta = umbral_bajo(yd, q, 0.90), umbral_alto(yd, q, 0.90)
        for etiqueta, t in [("bajo", tb), ("alto", ta)]:
            cortes.append({"modelo": nombre, "corte": etiqueta, "umbral": t, **metricas_corte(yd, q, t)})
    guardar_tabla(pd.DataFrame(cortes), "m9_cortes_modelos")

    oof, p0, p1 = oofs["xgboost"]
    p = oof["platt"]
    tb, ta = umbral_bajo(yd, p, 0.90), umbral_alto(yd, p, 0.90)
    ancho = p1 - p0
    cruza = ((p0 < tb) & (p1 >= tb)) | ((p0 < ta) & (p1 >= ta))
    nivel_d = np.where(p < tb, "bajo", np.where(p >= ta, "elevado", "no_concluyente"))
    nivel_d = np.where(cruza | (ancho > ANCHO_AMPLIO), "no_concluyente", nivel_d)
    guardar_tabla(curva_decision(yd, p), "m9_curva_decision_desarrollo")
    SALIDA["desarrollo"] = {
        "xgboost_platt": resumen(yd, p), "umbral_bajo": tb, "umbral_alto": ta,
        "bajo": metricas_corte(yd, p, tb), "alto": metricas_corte(yd, p, ta),
        "venn_abers_ancho_p95": float(np.nanquantile(ancho, 0.95)),
        "venn_abers_ancho_mediana": float(np.nanmedian(ancho)),
        "pct_cruza_corte": float(np.nanmean(cruza)), "niveles": niveles(yd, nivel_d),
        "prevalencia_ponderada": float(np.average(yd, weights=wd)),
        "media_ponderada_prob": float(np.average(p, weights=wd))}
    guardar()
    log("comparacion y calibracion listas")

    # ---------------- 2. experimento de balanceo (XGBoost y logistica, mismas particiones)
    razon = float((yd == 0).sum() / (yd == 1).sum())
    cat_idx = [i for i, c in enumerate(VARIABLES) if c in BINARIAS or c.startswith(("raza_", "empleo_"))]
    bal = []
    for nombre in ["logistica", "xgboost"]:
        for cond in ["sin_correccion", "pesos_de_clase", "sobremuestreo_aleatorio", "smote_nc"]:
            pasos = [("imputar", SimpleImputer(strategy="median"))]
            if cond == "sobremuestreo_aleatorio":
                pasos.append(("muestreo", RandomOverSampler(random_state=semilla())))
            elif cond == "smote_nc":
                pasos.append(("muestreo", SMOTENC(categorical_features=cat_idx, random_state=semilla())))
            if nombre == "logistica":
                clf = Pipeline([("escalar", StandardScaler()), ("lr", LogisticRegression(
                    max_iter=3000, class_weight="balanced" if cond == "pesos_de_clase" else None))])
            else:
                extra = {"scale_pos_weight": razon} if cond == "pesos_de_clase" else {}
                clf = XGBClassifier(**PARAMS, **extra, tree_method="hist", n_jobs=-1, random_state=semilla(),
                                    eval_metric="logloss")
            pasos.append(("modelo", clf))
            t0 = time.perf_counter()
            q = np.zeros(len(yd))
            for tr, va in ff:
                q[va] = ImbPipeline(pasos).fit(Xd.iloc[tr], yd[tr]).predict_proba(Xd.iloc[va])[:, 1]
            bal.append({"modelo": nombre, "condicion": cond, **resumen(yd, q)})
            log(f"balanceo {nombre} {cond}: AP {bal[-1]['ap']:.4f} media {bal[-1]['prob_media']:.3f} "
                f"({time.perf_counter() - t0:.0f} s)")
            guardar_tabla(pd.DataFrame(bal), "m9_balanceo")

    # ---------------- 3. modelo congelado con el desarrollo y prueba sellada (una sola vez)
    modelo_d = crear_modelo().fit(Xd, yd)
    cal_d = Platt().fit(oofs["xgboost"][0]["sin_calibrar"], yd)
    va_d = VennAbersCal().fit(oofs["xgboost"][0]["sin_calibrar"], yd)
    art_d = {"modelo": modelo_d, "calibrador": cal_d, "venn_abers": va_d, "variables": VARIABLES,
             "umbral_bajo": tb, "umbral_alto": ta, "ancho_intervalo_max": ANCHO_AMPLIO}
    joblib.dump(art_d, ART / "modelo_18_preguntas_desarrollo.joblib")
    pred_d = PredictorDiabetes(art_d)

    if RAPIDO:
        pru = X_all[X_all["conjunto"] == "prueba"].sample(5_000, random_state=0)
    else:
        Xp_v1, _, _ = cargar_prueba("M-full", confirmo_apertura_unica=True,
                                   motivo="Evaluacion unica del modelo de 18 preguntas (D14) congelado con el desarrollo")
        pru = X_all.loc[Xp_v1.index]
    Xp, yp = pru[VARIABLES], (cod.loc[pru.index] == 1).astype(int).to_numpy()
    wp = raw.loc[pru.index, "_LLCPWT"].to_numpy()
    rp = pred_d.predecir(Xp)
    pp = rp["probabilidad"].to_numpy()
    res = resumen(yp, pp)
    res.update({"prevalencia_ponderada": float(np.average(yp, weights=wp)),
                "media_ponderada_prob": float(np.average(pp, weights=wp)),
                "cumple_calibracion": bool(cumple_calibracion(res["pendiente"], res["intercepto"]))})
    ic = bootstrap(yp, pp)
    guardar_tabla(ic, "m9_prueba_ic95")
    prev = yp.mean()
    SALIDA["prueba"] = {
        "n": int(len(yp)), "positivos": int(yp.sum()), "metricas": res,
        "ic95": ic.set_index("metrica")[["ic95_inferior", "ic95_superior"]].to_dict("index"),
        "bajo": metricas_corte(yp, pp, tb), "alto": metricas_corte(yp, pp, ta),
        "niveles": niveles(yp, rp["nivel"].to_numpy()),
        "beneficio_neto": {k: {"modelo": beneficio_neto(yp, pp, t), "examinar_a_todos": prev - (1 - prev) * t / (1 - t)}
                           for k, t in [("bajo", tb), ("alto", ta)]},
        "prediabetes": {"sin_diagnostico": float(pp[yp == 0].mean()),
                        "prediabetes": float(pred_d.predecir(pre[VARIABLES])["probabilidad"].mean()),
                        "diabetes": float(pp[yp == 1].mean())}}
    guardar_tabla(curva_decision(yp, pp), "m9_curva_decision_prueba")
    eq15 = equidad(yp, pp, subgrupos(Xp, pru["educacion"].to_numpy(), pru["ingresos"].to_numpy()))
    guardar_tabla(pd.DataFrame(eq15), "m9_equidad_prueba")
    curvas = [curva_calibracion(yd, p, "desarrollo_cv"), curva_calibracion(yp, pp, "prueba_2015")]
    guardar()
    log(f"prueba: AP {res['ap']:.4f} AUROC {res['auroc']:.4f} pendiente {res['pendiente']:.3f}")

    # ---------------- 4. modelo final (100 %): prediabetes, SHAP
    final = joblib.load(ruta("artefactos") / "modelo_18_preguntas.joblib")
    final25 = joblib.load(ruta("artefactos") / "modelo_18_preguntas_2025.joblib")
    pf = PredictorDiabetes(final)
    SALIDA["final_prediabetes_2015"] = float(pf.predecir(pre[VARIABLES])["probabilidad"].mean())
    muestra = Xd.sample(min(20_000, len(Xd)), random_state=semilla())
    import xgboost as xgb
    booster = final["modelo"].named_steps["modelo"].get_booster()
    contrib = booster.predict(xgb.DMatrix(muestra, missing=np.nan), pred_contribs=True)[:, :-1]
    shap = pd.DataFrame(contrib, columns=VARIABLES)
    imp = pd.Series({g: float(shap[c].sum(axis=1).abs().mean()) for g, c in GRUPOS_VAR.items()})
    imp = imp.sort_values(ascending=False)
    guardar_tabla(pd.DataFrame({"variable": imp.index, "shap_medio_abs": imp.values,
                                "porcentaje": imp.values / imp.sum()}), "m9_importancia_shap")
    log("SHAP listo")

    # ---------------- 5. BRFSS 2025
    sub = CFG["subgrupos"]
    import pandas as _pd
    from src.config import RAIZ
    raw25, X25, cod25 = datos(2025)
    extra25 = _pd.concat([b[[sub["educacion"], sub["ingresos"]]] for b in _pd.read_sas(
        RAIZ / CFG["xpt"], format="xport", chunksize=50_000, encoding="latin-1")], ignore_index=True)
    m25 = cod25.isin([1, 3]).to_numpy()
    y25 = (cod25[m25] == 1).astype(int).to_numpy()
    X25m = X25[m25].reset_index(drop=True)
    p25_d = pred_d.predecir(X25m)["probabilidad"].to_numpy()
    p25_f = pf.predecir(X25m)["probabilidad"].to_numpy()
    r25 = PredictorDiabetes(final25).predecir(X25m)
    q25 = r25["probabilidad"].to_numpy()
    iA, iB = train_test_split(np.arange(len(y25)), test_size=0.5, stratify=y25, random_state=42)
    SALIDA["externa_2025"] = {
        "congelado_desarrollo": {**resumen(y25, p25_d), "bajo": metricas_corte(y25, p25_d, tb),
                                 "alto": metricas_corte(y25, p25_d, ta)},
        "final_100": resumen(y25, p25_f),
        "niveles_mitad_b_ajustado": niveles(y25[iB], r25["nivel"].to_numpy()[iB]),
        "prediabetes_final_sin_ajuste": {
            "sin_diagnostico": float(p25_f[y25 == 0].mean()),
            "prediabetes": float(pf.predecir(X25[(cod25 == 4).to_numpy()])["probabilidad"].mean()),
            "diabetes": float(p25_f[y25 == 1].mean())}}
    ex = extra25[m25].reset_index(drop=True)
    claves = subgrupos(X25m, ex[sub["educacion"]].to_numpy(), ex[sub["ingresos"]].to_numpy())
    claves = {k: np.asarray(v)[iB] for k, v in claves.items()}
    eq25 = equidad(y25[iB], p25_f[iB], claves, extra={"intercepto_ajustado": q25[iB]})
    guardar_tabla(pd.DataFrame(eq25), "m9_equidad_2025_mitad_b")
    curvas.append(curva_calibracion(y25, p25_f, "brfss_2025_sin_ajuste"))
    curvas.append(curva_calibracion(y25[iB], q25[iB], "brfss_2025_ajustado_mitad_b"))
    guardar_tabla(pd.concat(curvas), "m9_curvas_calibracion")
    guardar()
    log("listo")


if __name__ == "__main__":
    main()
