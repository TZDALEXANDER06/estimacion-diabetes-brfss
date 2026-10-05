"""Pruebas de fuga: el preprocesamiento aprende solo del fold de entrenamiento."""
import numpy as np
import pandas as pd

from src.config import grupos
from src.models.pipelines import crear_modelo
from src.models.validacion import folds


def _datos(n=2_000):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({f: rng.integers(0, 2, n).astype(float) for f in grupos()["M-risk"]})
    X["imc"] = rng.normal(28, 5, n)
    X["edad_grupo"] = rng.integers(1, 14, n).astype(float)
    X["tabaquismo"] = rng.integers(1, 5, n).astype(float)
    X.loc[X.sample(frac=0.1, random_state=1).index, "imc"] = np.nan
    y = pd.Series((rng.random(n) < 0.15).astype(int))
    return X, y


def test_imputacion_aprende_solo_del_entrenamiento():
    X, y = _datos()
    tr = np.arange(1000)
    X.loc[1000:, "imc"] = 99.0  # valores extremos solo fuera del entrenamiento
    m = crear_modelo("logistica", list(X.columns)).fit(X.iloc[tr], y.iloc[tr])
    imputador = m.named_steps["prep"].named_transformers_["num"].named_steps["imputar"]
    cols = m.named_steps["prep"].transformers_[0][2]
    mediana = imputador.statistics_[cols.index("imc")]
    assert mediana == np.nanmedian(X.iloc[tr]["imc"])


def test_todos_los_modelos_aceptan_valores_faltantes():
    X, y = _datos()
    for nombre in ["dummy", "logistica", "random_forest", "xgboost"]:
        p = crear_modelo(nombre, list(X.columns), {"n_estimators": 20} if nombre in ("random_forest", "xgboost") else None,
                         n_jobs=2).fit(X, y).predict_proba(X)[:, 1]
        assert np.all((p >= 0) & (p <= 1)), nombre


def test_folds_son_reproducibles_y_estratificados():
    _, y = _datos()
    a, b = folds(y), folds(y)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
    prev = [y.iloc[va].mean() for _, va in a]
    assert max(prev) - min(prev) < 0.02
