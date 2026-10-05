"""M6 — Congela el modelo final: se entrena con TODO el desarrollo, el calibrador se ajusta con predicciones
fuera de muestra (5 folds) y se guardan los umbrales y metadatos. Desde aqui el modelo no se modifica.

Uso:  python -m src.experiments.m6_congelar
"""
from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
from importlib import metadata

import joblib
from sklearn.model_selection import cross_val_predict

from src.config import RAIZ, ruta
from src.data.load import cargar_desarrollo
from src.eval.calibration import METODOS, VennAbersCal
from src.experiments.comun import mejores_parametros
from src.models.pipelines import crear_modelo
from src.models.validacion import folds
from src.utils import sha256_archivo


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RAIZ, text=True).strip()
    except Exception:
        return "desconocido"


def main() -> None:
    sel = json.loads((ruta("reportes") / "m6_seleccion.json").read_text(encoding="utf-8"))
    X, y, _ = cargar_desarrollo(sel["grupo"])
    params = mejores_parametros(sel["modelo"], sel["grupo"])
    base = crear_modelo(sel["modelo"], list(X.columns), params)
    cruda_oof = cross_val_predict(base, X, y, cv=folds(y), method="predict_proba")[:, 1]
    calibrador = METODOS[sel["metodo_calibracion"]]().fit(cruda_oof, y.to_numpy())
    venn_abers = VennAbersCal().fit(cruda_oof, y.to_numpy())
    modelo = crear_modelo(sel["modelo"], list(X.columns), params).fit(X, y)

    artefacto = {
        "modelo": modelo, "calibrador": calibrador, "venn_abers": venn_abers, "variables": list(X.columns),
        "umbral_bajo": sel["umbral_bajo"], "umbral_alto": sel["umbral_alto"],
        "ancho_intervalo_max": sel["intervalo_venn_abers"]["ancho_p95"],
    }
    destino = ruta("artefactos") / "modelo_final.joblib"
    joblib.dump(artefacto, destino)
    meta = {
        "creado": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_sha(),
        "seleccion": sel,
        "hiperparametros": params,
        "variables": list(X.columns),
        "n_entrenamiento": int(len(y)),
        "sha256": {"artefacto": sha256_archivo(destino), "cohorte": sha256_archivo(ruta("cohorte")),
                   "particiones_sellado": ruta("hash_particiones").read_text().strip(),
                   "variables_toml": sha256_archivo(RAIZ / "configs" / "variables.toml")},
        "entorno": {"python": platform.python_version(),
                    **{p: metadata.version(p) for p in ["scikit-learn", "xgboost", "venn-abers", "pandas", "numpy"]}},
        "uso_previsto": "Estimacion academica de la probabilidad de un diagnostico de diabetes DECLARADO (BRFSS 2015, EE. UU.).",
        "uso_contraindicado": "Diagnostico medico; decisiones clinicas; poblaciones fuera de EE. UU. sin revalidacion.",
        "estado": "CONGELADO: el conjunto de prueba aun no se ha abierto.",
    }
    (ruta("artefactos") / "modelo_final.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
