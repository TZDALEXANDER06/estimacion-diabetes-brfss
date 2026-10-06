"""Graficos del proyecto con un solo estilo. Paleta categorica validada para daltonismo (4 primeros tonos);
como dos tonos tienen contraste < 3:1, cada grafico va acompanado de etiquetas visibles o de su tabla."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUPERFICIE, TEXTO, TEXTO_2, REJILLA = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
CATEGORICA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # orden fijo, nunca ciclado
MODELO_COLOR = {"logistica": CATEGORICA[0], "random_forest": CATEGORICA[1], "xgboost": CATEGORICA[2],
                "dummy": "#9a9893"}
MODELO_NOMBRE = {"logistica": "Regresion logistica", "random_forest": "Random Forest", "xgboost": "XGBoost",
                 "dummy": "Clasificador base"}
GRUPO_COLOR = {"M-core": "#86b6ef", "M-risk": "#3987e5", "M-clin": "#1c5cab", "M-full": "#0d366b"}  # ordinal, un tono
REFERENCIA = "#9a9893"


def estilo() -> None:
    plt.rcParams.update({
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
        "axes.edgecolor": REJILLA, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
        "text.color": TEXTO, "axes.titlecolor": TEXTO, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
        "figure.dpi": 110, "axes.axisbelow": True,
    })


def curva_calibracion(ax, y, p, etiqueta: str, color: str, bins: int = 10) -> None:
    """Curva de fiabilidad por deciles de probabilidad predicha (con la diagonal ideal)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    g = df.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"))
    ax.plot(g["pred"], g["obs"], marker="o", markersize=6, color=color, label=etiqueta)
    lim = max(g["pred"].max(), g["obs"].max()) * 1.05
    ax.plot([0, lim], [0, lim], linestyle="--", linewidth=1, color=REFERENCIA)
    ax.set_xlabel("Probabilidad predicha (media del decil)")
    ax.set_ylabel("Proporcion observada con diabetes")


def barras_con_error(ax, etiquetas, valores, errores, colores, formato="{:.3f}", referencia=None,
                     texto_referencia="") -> None:
    """Barras horizontales con desviacion entre folds y el valor escrito al final de cada barra."""
    y = np.arange(len(etiquetas))
    ax.barh(y, valores, xerr=errores, color=colores, height=0.6, error_kw={"ecolor": TEXTO_2, "linewidth": 1})
    for yi, v in zip(y, valores):
        ax.text(v, yi, "  " + formato.format(v), va="center", color=TEXTO, fontsize=9)
    ax.set_yticks(y, etiquetas)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if referencia is not None:
        ax.axvline(referencia, color=REFERENCIA, linestyle="--", linewidth=1)
        ax.text(referencia, len(etiquetas) - 0.6, " " + texto_referencia, color=TEXTO_2, fontsize=8, va="center")


def curva_decision(ax, tabla: pd.DataFrame, color: str = CATEGORICA[0], etiqueta: str = "Modelo") -> None:
    ax.plot(tabla["umbral"], tabla["modelo"], color=color, label=etiqueta)
    ax.plot(tabla["umbral"], tabla["examinar_a_todos"], color=CATEGORICA[1], linestyle="--", label="Examinar a todos")
    ax.axhline(0, color=REFERENCIA, linewidth=1, label="No examinar a nadie")
    ax.set_ylim(-0.02, max(tabla["modelo"].max(), tabla["examinar_a_todos"].max()) * 1.15)
    ax.set_xlabel("Umbral de probabilidad")
    ax.set_ylabel("Beneficio neto")
    ax.legend()
