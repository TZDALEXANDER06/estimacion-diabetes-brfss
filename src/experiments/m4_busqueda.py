"""M4 — Busqueda de hiperparametros (optimiza log-loss; tambien registra AP).

Se ajusta sobre M-risk (el que se despliega) y M-full (el techo); los mejores parametros
se reutilizan en M-core y M-clin (decision D5).

Uso:  python -m src.experiments.m4_busqueda            (todo, unas 3 horas)
      python -m src.experiments.m4_busqueda xgboost M-risk
"""
from __future__ import annotations

import json
import sys

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV

from src.config import ruta, semilla
from src.data.load import cargar_desarrollo
from src.models.pipelines import crear_modelo
from src.models.validacion import folds
from src.utils import cronometro, guardar_tabla

ESPACIOS = {
    "logistica": ({"modelo__C": loguniform(1e-3, 1e2)}, 12),
    "xgboost": ({
        "modelo__n_estimators": randint(100, 801),
        "modelo__max_depth": randint(2, 7),
        "modelo__learning_rate": loguniform(0.02, 0.3),
        "modelo__subsample": uniform(0.6, 0.4),
        "modelo__colsample_bytree": uniform(0.6, 0.4),
        "modelo__min_child_weight": loguniform(1, 50),
        "modelo__reg_lambda": loguniform(0.1, 10),
    }, 40),
    "random_forest": ({
        "modelo__n_estimators": randint(200, 501),
        "modelo__max_depth": [None, 8, 12, 16, 24],
        "modelo__min_samples_leaf": randint(10, 201),
        "modelo__max_features": ["sqrt", 0.3, 0.5],
        "modelo__max_samples": [0.5, 0.7, None],
    }, 15),
}
ARCHIVO = "m4_mejores_parametros.json"


def buscar(modelo: str, grupo: str) -> dict:
    X, y, _ = cargar_desarrollo(grupo)
    espacio, n_iter = ESPACIOS[modelo]
    busq = RandomizedSearchCV(crear_modelo(modelo, list(X.columns)), espacio, n_iter=n_iter,
                              scoring={"log_loss": "neg_log_loss", "ap": "average_precision"},
                              refit=False, cv=folds(y), n_jobs=1, random_state=semilla(), verbose=1)
    with cronometro(f"busqueda {modelo} {grupo}"):
        busq.fit(X, y)
    res = pd.DataFrame(busq.cv_results_).drop(columns=["params"])
    guardar_tabla(res, f"m4_busqueda_{modelo}_{grupo}")
    mejor = int(res["rank_test_log_loss"].idxmin())
    params = {k.replace("modelo__", ""): (v.item() if hasattr(v, "item") else v)
              for k, v in busq.cv_results_["params"][mejor].items()}
    return {"params": params, "log_loss": float(-res.loc[mejor, "mean_test_log_loss"]),
            "ap": float(res.loc[mejor, "mean_test_ap"])}


def main(argv: list[str]) -> None:
    destino = ruta("reportes") / ARCHIVO
    mejores = json.loads(destino.read_text()) if destino.exists() else {}
    tareas = [(m, g) for m in ["logistica", "xgboost", "random_forest"] for g in ["M-risk", "M-full"]]
    if len(argv) == 2:
        tareas = [(argv[0], argv[1])]
    for modelo, grupo in tareas:
        if len(argv) != 2 and grupo in mejores.get(modelo, {}):
            print(f"{modelo} {grupo}: ya estaba hecho, se omite (para repetirlo, ejecutelo de forma individual)")
            continue
        mejores.setdefault(modelo, {})[grupo] = buscar(modelo, grupo)
        destino.write_text(json.dumps(mejores, indent=2, ensure_ascii=False))  # se guarda tras cada tarea
        print(modelo, grupo, mejores[modelo][grupo])


if __name__ == "__main__":
    main(sys.argv[1:])
