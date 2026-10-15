"""Validacion externa temporal del modelo CONGELADO con BRFSS 2025 (diez anos despues).
El modelo no se modifica: solo se aplica y se mide.

Uso:  python -m src.validacion.externa_2025
"""
from __future__ import annotations

import html
import json
import re
import tomllib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import RAIZ, ruta, variables
from src.data.build_cohort import recodificar
from src.eval.metrics import intercepto_calibracion, resumen
from src.experiments.m6_calibracion import wilson
from src.models.predictor import PredictorDiabetes
from src.utils import guardar_tabla

CFG = tomllib.loads((RAIZ / "configs" / "validacion_2025.toml").read_text(encoding="utf-8"))
_FILA = re.compile(r"(\d+ - \d+|\d+|BLANK) (.*?) ([\d,]+) (\d+\.\d+|\.) (\d+\.\d+|\.)")


def frecuencias_codebook(variables_: list[str]) -> pd.DataFrame:
    """Frecuencias oficiales del codebook 2025 (HTML) para comparar con el archivo."""
    t = (RAIZ / CFG["codebook"]).read_text(encoding="utf-8", errors="ignore")
    txt = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))
    filas = []
    for v in variables_:
        k = [m.start() for m in re.finditer(r"SAS Variable Name: " + re.escape(v) + r"\b", txt)][-1]
        bloque = txt[k:]
        bloque = bloque[bloque.find("Weighted Percentage") + 19: bloque.find("Label:", 30)]
        for m in _FILA.finditer(bloque):
            filas.append((v, m.group(1), int(m.group(3).replace(",", ""))))
    return pd.DataFrame(filas, columns=["variable", "valor", "frecuencia_codebook"])


def frecuencias_xpt(df: pd.DataFrame, cb: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (v, valor), _ in cb.groupby(["variable", "valor"], sort=False):
        s = df[v]
        if valor == "BLANK":
            n = s.isna().sum()
        elif " - " in valor:
            lo, hi = (float(x) for x in valor.split(" - "))
            n = ((s >= lo) & (s <= hi)).sum()
        else:
            n = (s == float(valor)).sum()
        filas.append((v, valor, int(n)))
    return pd.DataFrame(filas, columns=["variable", "valor", "frecuencia_xpt"])


def metricas_corte(y, p, t) -> dict:
    yh = (p >= t).astype(int)
    tn, fn = int(((yh == 0) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    return {"precision": precision_score(y, yh, zero_division=0), "recall": recall_score(y, yh),
            "f1": f1_score(y, yh), "especificidad": tn / int((y == 0).sum()), "vpn": tn / max(tn + fn, 1),
            "marcados": float(yh.mean())}


def cargar_2025() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Columnas crudas de BRFSS 2025 y las variables del modelo recodificadas con las reglas de 2015."""
    origen, sub = CFG["origen"], CFG["subgrupos"]
    cols = list(dict.fromkeys([CFG["objetivo"], CFG["peso"], *origen.values(), *sub.values()]))
    partes = [b[cols] for b in pd.read_sas(RAIZ / CFG["xpt"], format="xport", chunksize=50_000, encoding="latin-1")]
    raw = pd.concat(partes, ignore_index=True)
    reglas = variables()["features"]
    return raw, pd.DataFrame({f: recodificar(raw[o], reglas[f]) for f, o in origen.items()})


def main() -> None:
    origen, sub = CFG["origen"], CFG["subgrupos"]
    raw, X = cargar_2025()

    cb = frecuencias_codebook([CFG["objetivo"], *origen.values()])
    chequeo = cb.merge(frecuencias_xpt(raw, cb), on=["variable", "valor"])
    chequeo["coincide"] = chequeo.frecuencia_codebook == chequeo.frecuencia_xpt
    guardar_tabla(chequeo, "v2025_verificacion_codebook")

    cod = raw[CFG["objetivo"]]
    pred = PredictorDiabetes.cargar()
    modelo = cod.isin([1, 3]).to_numpy()
    y = (cod[modelo] == 1).astype(int).to_numpy()
    w = raw.loc[modelo, CFG["peso"]].to_numpy()
    r = pred.predecir(X[modelo])
    p = r["probabilidad"].to_numpy()

    res = resumen(y, p)
    res.update({"prevalencia_ponderada": float(np.average(y, weights=w)),
                "media_ponderada_probabilidades": float(np.average(p, weights=w))})
    a = pred.a
    cortes = {nombre: {"umbral": t, **metricas_corte(y, p, t)}
              for nombre, t in [("bajo", a["umbral_bajo"]), ("alto", a["umbral_alto"])]}
    zonas = []
    for z in ["bajo", "no_concluyente", "elevado"]:
        mk = (r["nivel"] == z).to_numpy()
        lo, hi = wilson(int(y[mk].sum()), int(mk.sum()))
        zonas.append({"nivel": z, "personas": int(mk.sum()), "porcentaje": float(mk.mean()),
                      "prevalencia_observada": float(y[mk].mean()), "ic95_inferior": lo, "ic95_superior": hi})
    guardar_tabla(pd.DataFrame(zonas), "v2025_niveles")

    # H4: grupo de prediabetes 2025, nunca visto
    grupos = {"sin_diagnostico": cod == 3, "prediabetes": cod == 4, "diabetes": cod == 1}
    probe = {g: float(pred.predecir(X[m.to_numpy()])["probabilidad"].mean()) for g, m in grupos.items()}

    # Equidad: calibracion y discriminacion por subgrupos
    edad = pd.cut(X.loc[modelo, "edad_grupo"], [0, 5, 9, 13], labels=["18-44", "45-64", "65+"])
    claves = {"sexo": np.where(X.loc[modelo, "sexo_mujer"] == 1, "mujer", "hombre"), "edad": edad.astype(str),
              "educacion": raw.loc[modelo, sub["educacion"]].astype("Int64").astype(str).to_numpy(),
              "ingresos": raw.loc[modelo, sub["ingresos"]].astype("Int64").astype(str).to_numpy()}
    eq = []
    for dim, val in claves.items():
        val = np.asarray(val).astype(str)
        for g in sorted(set(val)):
            mk = np.asarray(val) == g
            if g in ("9", "<NA>", "nan") or mk.sum() < 500 or len(set(y[mk])) < 2:
                continue
            s = resumen(y[mk], p[mk])
            eq.append({"dimension": dim, "grupo": g, "n": int(mk.sum()), "prevalencia": s["prevalencia"],
                       "prob_media": s["prob_media"], "ap": s["ap"], "auroc": s["auroc"],
                       "pendiente": s["pendiente"], "intercepto": s["intercepto"]})
    guardar_tabla(pd.DataFrame(eq), "v2025_equidad")
    pd.DataFrame({"y": y, "p": p}).to_parquet(ruta("cohorte").parent / "v2025_predicciones.parquet")

    salida = {"n_modelo": int(modelo.sum()), "n_prediabetes": int((cod == 4).sum()),
              "codebook_coincide": bool(chequeo.coincide.all()), "metricas": res, "cortes": cortes,
              "sonda_prediabetes": probe,
              "intercepto_que_corregiria": float(intercepto_calibracion(y, p))}
    (ruta("reportes") / "v2025_resultados.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
