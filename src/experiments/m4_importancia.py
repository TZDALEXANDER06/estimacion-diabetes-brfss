"""M4 — Importancia de variables: por permutacion (logistica y XGBoost) y SHAP global (XGBoost).
Se calcula en el fold 0 de desarrollo: se ajusta con su entrenamiento y se mide en su validacion.

Uso:  python -m src.experiments.m4_importancia
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.config import ruta, semilla
from src.data.load import cargar_desarrollo
from src.experiments.comun import mejores_parametros
from src.models.pipelines import crear_modelo
from src.models.validacion import folds
from src.utils import guardar_tabla


def main() -> None:
    figuras = ruta("reportes") / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    filas, shap_filas = [], []
    for grupo in ["M-risk", "M-full"]:
        X, y, _ = cargar_desarrollo(grupo)
        tr, va = folds(y)[0]
        for modelo in ["logistica", "xgboost"]:
            m = crear_modelo(modelo, list(X.columns), mejores_parametros(modelo, grupo)).fit(X.iloc[tr], y.iloc[tr])
            pi = permutation_importance(m, X.iloc[va], y.iloc[va], scoring="average_precision",
                                        n_repeats=5, random_state=semilla(), n_jobs=1)
            for f, media, de in zip(X.columns, pi.importances_mean, pi.importances_std):
                filas.append({"grupo": grupo, "modelo": modelo, "variable": f, "caida_ap": media, "caida_ap_de": de})
            if modelo == "xgboost":
                muestra = X.iloc[va].sample(5000, random_state=semilla())
                valores = shap.TreeExplainer(m.named_steps["modelo"]).shap_values(muestra)
                for f, v in zip(X.columns, np.abs(valores).mean(axis=0)):
                    shap_filas.append({"grupo": grupo, "variable": f, "shap_medio_abs": v})
                plt.figure()
                shap.summary_plot(valores, muestra, show=False, max_display=len(X.columns))
                plt.title(f"SHAP — XGBoost, {grupo}")
                plt.tight_layout()
                plt.savefig(figuras / f"m4_shap_xgboost_{grupo}.png", dpi=130)
                plt.close("all")
            print(grupo, modelo, "listo")
    imp = pd.DataFrame(filas).sort_values(["grupo", "modelo", "caida_ap"], ascending=[True, True, False])
    guardar_tabla(imp, "m4_importancia_permutacion")
    guardar_tabla(pd.DataFrame(shap_filas).sort_values(["grupo", "shap_medio_abs"], ascending=[True, False]),
                  "m4_importancia_shap")


if __name__ == "__main__":
    main()
