"""M4 — Ablacion: los 3 modelos (con sus mejores hiperparametros) sobre los grupos anidados de variables,
mas M-full sin las 3 variables plausiblemente posteriores al diagnostico (hipotesis H2).

Uso:  python -m src.experiments.m4_ablacion
"""
from __future__ import annotations

import pandas as pd

from src.config import ruta
from src.data.load import cargar_desarrollo
from src.experiments.comun import mejores_parametros
from src.models.pipelines import crear_modelo
from src.models.validacion import agregar, validar
from src.utils import cronometro, guardar_tabla

GRUPOS = ["M-core", "M-risk", "M-clin", "M-full", "M-full-sin-consecuencias"]
MODELOS = ["logistica", "random_forest", "xgboost"]


def main() -> None:
    oof_dir = ruta("cohorte").parent / "oof"
    oof_dir.mkdir(exist_ok=True)
    por_fold = []
    for grupo in GRUPOS:
        X, y, _ = cargar_desarrollo(grupo)
        for modelo in MODELOS:
            with cronometro(f"{grupo} {modelo}"):
                res, oof = validar(crear_modelo(modelo, list(X.columns), mejores_parametros(modelo, grupo)),
                                   X, y, {"grupo": grupo, "modelo": modelo})
            por_fold.append(res)
            pd.DataFrame({"oof": oof, "y": y.to_numpy()}, index=X.index).to_parquet(
                oof_dir / f"m4_{modelo}_{grupo}.parquet")
            print(f"   AP={res.ap.mean():.4f}  AUROC={res.auroc.mean():.4f}  pendiente={res.pendiente.mean():.2f}")
    todo = pd.concat(por_fold)
    guardar_tabla(todo, "m4_ablacion_por_fold")
    guardar_tabla(agregar(todo, ["grupo", "modelo"]), "m4_ablacion")


if __name__ == "__main__":
    main()
