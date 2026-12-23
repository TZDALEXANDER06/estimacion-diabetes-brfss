"""Genera notebooks/modelado_completo.ipynb: el cuaderno que explica y muestra todo el modelado.

El cuaderno no entrena nada: lee los resultados que dejaron los scripts de src/ (reports/, data/processed/ y
artifacts/) y los presenta en orden CRISP-DM. Tampoco vuelve a abrir el conjunto de prueba: usa las predicciones que
guardo src.validacion.prueba_2015 en su unica ejecucion.

Uso (desde modelado-diabetes):
    python notebooks/construir_cuaderno.py
    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/modelado_completo.ipynb
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

CELDAS: list = []


def md(texto: str) -> None:
    CELDAS.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto: str) -> None:
    CELDAS.append(nbf.v4.new_code_cell(texto.strip("\n")))


# =====================================================================================================================
md("""
# Estimación de la probabilidad de diabetes declarada con aprendizaje automático (BRFSS)

Cuaderno de modelado del proyecto de titulación *Estimación de la probabilidad de diabetes declarada mediante un modelo
de aprendizaje automático calibrado y explicable y su despliegue en un sistema web a partir de datos del BRFSS*
(PUCE, Ingeniería en Sistemas).

**Qué hace el modelo:** a partir de 13 preguntas que cualquier persona puede responder sin exámenes, estima qué tan
parecido es su perfil al de quienes **declararon** tener diabetes en la encuesta BRFSS de los CDC de Estados Unidos.
**No es un diagnóstico médico.**

**Cómo está hecho este cuaderno:** no entrena modelos. Los cálculos pesados están en los scripts de `src/` (ver
`README.md`) y guardan sus resultados en `reports/`. Aquí solo se leen y se explican, así que el cuaderno corre
completo en menos de un minuto y siempre muestra los mismos números. El conjunto de prueba se abrió **una sola vez**
(sección 5a) y este cuaderno no lo vuelve a abrir.
""")

md("""
## Cómo leer este cuaderno

Cada sección tiene la misma estructura: **qué se hizo**, el **resultado** (tabla o gráfico) y una **lectura** en
lenguaje sencillo. Estas son las medidas que aparecen en todo el documento:

| Medida | Qué significa | Cómo se lee |
|---|---|---|
| **AP** (precisión promedio) | Qué tan bien pone el modelo a las personas con diabetes por delante de las demás | De 0 a 1. Un modelo que adivina obtiene la prevalencia (0,133). **Más alto es mejor** |
| **AUROC** | Si se toma al azar una persona con diabetes y otra sin ella, probabilidad de que el modelo dé más riesgo a la primera | 0,5 = azar; 1 = perfecto. Más de 0,8 se considera buena discriminación |
| **Brier** | Error promedio de las probabilidades | **Más bajo es mejor**. El **BSS** dice cuánto mejora frente a decir siempre la prevalencia (0 = nada) |
| **Pérdida logarítmica** | Castiga mucho una probabilidad muy segura y equivocada | Más bajo es mejor. Es lo que optimiza la búsqueda de hiperparámetros |
| **Pendiente e intercepto de calibración** | Si el modelo dice 20 %, ¿ocurre en 20 de cada 100? | Ideal: pendiente 1 e intercepto 0. Se exige pendiente 0,90–1,10 e \\|intercepto\\| ≤ 0,10 |
| **Sensibilidad** (en inglés *recall*) | De las personas con diabetes, cuántas marca el corte | Se exige ≥ 0,90 en el corte bajo |
| **Especificidad** | De las personas sin diabetes, cuántas deja fuera el corte | Se exige ≥ 0,90 en el corte alto |
| **Precisión** (*precision*) y **VPN** | De los marcados, cuántos tienen diabetes; de los no marcados, cuántos no la tienen | Más alto es mejor |
| **F1** | Equilibrio entre precisión y sensibilidad | Más alto es mejor |
| **Exactitud** (*accuracy*) | Proporción de personas bien clasificadas | Engaña con clases desbalanceadas: marcar a nadie ya da 0,87. Por eso no se usa para elegir el modelo |
| **Beneficio neto** | Utilidad del modelo para decidir a quién examinar, frente a examinar a todos o a nadie | El modelo es útil donde su curva queda por encima de las dos referencias |

**Validación cruzada de 5 partes:** los datos de desarrollo se dividen en 5 partes; el modelo se entrena con 4 y se
evalúa en la quinta, rotando. Así cada persona recibe una predicción **fuera de muestra**, hecha por un modelo que no
la vio al entrenar.
""")

md("""
## Resumen de resultados

| Pregunta | Respuesta |
|---|---|
| ¿Qué modelo se eligió? | **XGBoost con 13 variables, calibrado con el método de Platt** (sección 4.7) |
| ¿Supera a los demás? | Sí, por poco: AP 0,408 frente a 0,405 de Random Forest, 0,374 de la regresión logística y 0,133 del clasificador base |
| ¿Generaliza a personas que no vio? | Sí. En el conjunto de prueba (abierto una sola vez): AP 0,407 y AUROC 0,823, casi iguales a la validación cruzada |
| ¿Sus probabilidades son confiables? | Sí: en la prueba, pendiente 1,01 e intercepto −0,003 |
| ¿Funciona diez años después (BRFSS 2025)? | Discrimina casi igual (AUROC 0,803), pero subestimaba el riesgo; un ajuste del intercepto lo corrigió (sección 5c) |
| ¿Qué se publica? | El mismo modelo reentrenado con las 429.360 personas de 2015 y ajustado a 2025, con cortes de 8,1 % y 32,5 % |
| ¿Dónde se usa? | En la aplicación web https://estimacion-diabetes-brfss.vercel.app |

## Recorrido según CRISP-DM

| Fase CRISP-DM | Secciones | Qué se responde |
|---|---|---|
| 1. Comprensión del problema | 1 | Qué se predice y qué se considera éxito |
| 2. Comprensión de los datos | 2.1–2.5 | De dónde salen los datos y cómo son |
| 3. Preparación de los datos | 3.1–3.2 | Qué variables entran y cuáles se excluyen |
| 4. Modelado | 4.1–4.8 | Qué modelo funciona mejor y por qué |
| 5. Evaluación | 5, 5a, 5b, 5c | Cómo se comporta con datos nuevos, en otro año y por grupos |
| 6. Despliegue | 6.1–6.4 | Qué modelo se publica y cómo se usa |
""")

code("""
# Preparación: rutas, librerías y funciones de apoyo para mostrar tablas legibles
import json
import sys
import warnings
from pathlib import Path

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(RAIZ))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

from src import viz

viz.estilo()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
REP = RAIZ / "reports"
OOF = RAIZ / "data" / "processed" / "oof"

NOMBRES = {
    "modelo": "Modelo", "grupo": "Grupo", "metodo": "Calibración", "condicion": "Condición", "metrica": "Métrica",
    "ap": "AP", "ap_de": "AP (desv.)", "auroc": "AUROC", "auroc_de": "AUROC (desv.)", "brier": "Brier", "bss": "BSS",
    "log_loss": "Pérdida log.", "pendiente": "Pendiente", "intercepto": "Intercepto", "prob_media": "Prob. media",
    "prevalencia_real": "Prevalencia real", "cumple_calibracion": "Cumple calibración",
}
MODELOS = {"dummy": "Clasificador base", "logistica": "Regresión logística", "random_forest": "Random Forest",
           "xgboost": "XGBoost"}
ORDEN_NIVELES = ["bajo", "no_concluyente", "elevado"]


def tabla(df, decimales=3):
    \"\"\"Renombra columnas al español, traduce nombres de modelos y redondea.\"\"\"
    t = df.rename(columns=NOMBRES).copy()
    for c in ("Modelo",):
        if c in t:
            t[c] = t[c].map(lambda m: MODELOS.get(m, m))
    return t.round(decimales)


def ic_wilson(k, n, z=1.96):
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margen = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - margen, centro + margen


def niveles(y, p, corte_bajo, corte_alto, p0=None, p1=None, ancho_max=0.05):
    \"\"\"Niveles de resultado con la regla publicada (D7 + D13): por debajo del corte bajo = bajo; desde el corte
    alto = elevado; entre ambos, o si el intervalo de Venn-Abers cruza un corte o mide más de 5 puntos, no concluyente.\"\"\"
    y, p = np.asarray(y), np.asarray(p)
    nivel = np.where(p < corte_bajo, "bajo", np.where(p >= corte_alto, "elevado", "no_concluyente"))
    if p0 is not None:
        p0, p1 = np.asarray(p0), np.asarray(p1)
        cruza = ((p0 < corte_bajo) & (p1 >= corte_bajo)) | ((p0 < corte_alto) & (p1 >= corte_alto))
        nivel = np.where(cruza | ((p1 - p0) > ancho_max), "no_concluyente", nivel)
    filas = []
    for n in ORDEN_NIVELES:
        m = nivel == n
        li, ls = ic_wilson(y[m].sum(), m.sum())
        filas.append({"Nivel": n.replace("_", " "), "Personas": int(m.sum()), "% de personas": 100 * m.mean(),
                      "% con diabetes declarada": 100 * y[m].mean(), "IC 95 % inferior": 100 * li,
                      "IC 95 % superior": 100 * ls})
    return pd.DataFrame(filas).round(1)


def en_corte(y, p, corte):
    \"\"\"Métricas de un corte: se marca a quien tiene probabilidad >= corte.\"\"\"
    y, marcado = np.asarray(y), np.asarray(p) >= corte
    vp, fp = (marcado & (y == 1)).sum(), (marcado & (y == 0)).sum()
    fn, vn = (~marcado & (y == 1)).sum(), (~marcado & (y == 0)).sum()
    return {"Corte": corte, "Exactitud (accuracy)": (vp + vn) / len(y), "Sensibilidad (recall)": vp / (vp + fn),
            "Especificidad": vn / (vn + fp), "Precisión (precision)": vp / (vp + fp), "VPN": vn / (vn + fn),
            "F1": 2 * vp / (2 * vp + fp + fn), "% marcados": 100 * marcado.mean()}


sel = json.loads((REP / "m6_seleccion.json").read_text(encoding="utf-8"))   # modelo elegido y cortes de 2015
print("Listo. Modelo seleccionado:", MODELOS[sel["modelo"]], "| cortes:", round(sel["umbral_bajo"], 4), "y",
      round(sel["umbral_alto"], 4))
""")

# =====================================================================================================================
md("""
---
# Fase 1 · Comprensión del problema

**TRIPOD+AI:** contexto y objetivo, uso previsto, población y definición del resultado. **Decisiones:** D1 y D4.

- **Objetivo:** estimar la probabilidad de que el perfil de una persona corresponda al de quienes **declararon** un
  diagnóstico de diabetes, para orientarla sobre la conveniencia de una prueba de glucosa.
- **Variable objetivo:** `diabetes_declarada` = 1 si respondió “sí” en `DIABETE3` (código 1) y 0 si respondió “no”
  (código 3). La prediabetes (código 4) no se usa para entrenar: se reserva como grupo de comprobación (hipótesis H4).
- **Criterios de éxito, en este orden:** (1) probabilidades calibradas: pendiente 0,90–1,10 e |intercepto| ≤ 0,10;
  (2) la mayor AP entre los modelos calibrados; (3) beneficio neto en umbrales de 5 % a 20 %.
- **Error que no se acepta:** decir “nivel bajo” a quien tiene diabetes. Por eso el corte bajo exige una sensibilidad
  de al menos 90 %.
- **Uso no previsto:** diagnóstico médico o decisiones clínicas.

**Hipótesis del proyecto:** H1, un modelo de pocas preguntas rinde casi como uno de 21; H2, la ventaja de 21 variables
viene de variables que son consecuencia del diagnóstico; H3, el balanceo de clases no mejora la identificación y
distorsiona las probabilidades; H4, las personas con prediabetes reciben una probabilidad intermedia.
""")

# =====================================================================================================================
md("""
---
# Fase 2 · Comprensión de los datos

**TRIPOD+AI:** fuente de datos, participantes, flujo de exclusiones y partición. **Decisiones:** D1 y D2.

## 2.1 Flujo de exclusiones
Cuántas personas quedan en cada paso, partiendo de las 441.456 entrevistas del archivo original del CDC (`LLCP2015.XPT`).
""")
code("""pd.read_csv(REP / "flujo_exclusiones.csv").rename(columns={"paso": "Paso", "personas": "Personas"})""")
md("""
**Lectura:** se excluye a quien solo tuvo diabetes en el embarazo o no dio una respuesta válida. Quedan 429.360
personas para el modelo, de las cuales 57.256 (13,3 %) declararon diabetes; las 7.690 con prediabetes se guardan aparte.

## 2.2 Verificación contra el libro de códigos oficial
Se comparan las frecuencias de cada código en el archivo con las del *BRFSS 2015 Codebook Report*. Si la lectura o la
codificación fallaran, aparecerían diferencias.
""")
code("""
cb = pd.read_csv(RAIZ / "configs" / "codebook_frecuencias.csv", dtype={"valor": str})
fr = pd.read_csv(REP / "frecuencias_crudas.csv", dtype={"valor": str})
m = cb.merge(fr, on=["variable", "valor"], suffixes=("_codebook", "_xpt"), how="outer")
print(f"Variables verificadas: {m.variable.nunique()} | categorías: {len(m)} | "
      f"diferencias: {(m.frecuencia_codebook != m.frecuencia_xpt).sum()}")
ESPANOL = {"1": "Sí, tiene diabetes", "2": "Sí, pero solo durante el embarazo", "3": "No",
           "4": "No, pero tiene prediabetes o diabetes limítrofe", "7": "No sabe o no está seguro",
           "9": "Se negó a responder", "BLANK": "No se preguntó o falta el dato"}
d3 = m[m.variable == "DIABETE3"].copy()
d3["Significado"] = d3.valor.map(ESPANOL)
d3[["valor", "Significado", "etiqueta", "frecuencia_codebook", "frecuencia_xpt"]].rename(columns={
    "valor": "Código", "etiqueta": "Etiqueta original del CDC (inglés)",
    "frecuencia_codebook": "Personas según el CDC", "frecuencia_xpt": "Personas contadas en el archivo"})
""")
md("""
**Lectura:** la tabla muestra la pregunta de diabetes como ejemplo. Las etiquetas se dejan también en inglés, tal como
aparecen en el documento del CDC, porque son la referencia que se está comparando. Las 102 categorías de las 22
variables coinciden exactamente con el documento oficial: el archivo se leyó y se codificó bien.

## 2.3 Prevalencia cruda y ponderada
La encuesta no es proporcional a la población: tiene más personas mayores de las que le corresponderían. Los pesos
muestrales lo corrigen. La diferencia importa para saber a qué población se refiere la probabilidad (decisión D8).
""")
code("""
pd.read_csv(REP / "prevalencias.csv").rename(columns={"poblacion": "Población", "prevalencia_cruda": "Cruda",
                                                      "prevalencia_ponderada": "Ponderada"}).round(4)
""")
md("""
## 2.4 Particiones selladas
Desarrollo (85 %) y prueba (15 %), estratificadas para que ambas tengan la misma prevalencia. La partición se guardó
con una huella SHA-256: si alguien la cambiara, las pruebas automáticas fallarían.
""")
code("""
pd.read_csv(REP / "particiones_resumen.csv").rename(columns={"conjunto": "Conjunto", "personas": "Personas",
                                                             "positivos": "Con diabetes", "prevalencia": "Prevalencia"})
""")
md("""
## 2.5 Exploración (solo con el conjunto de desarrollo)
La exploración usa únicamente desarrollo, para que nada de lo que se vea influya en la evaluación final.
""")
code("""
from src.data.load import cargar_desarrollo

X, y, w = cargar_desarrollo("M-full")
print(f"Desarrollo: {len(X):,} personas, {X.shape[1]} variables candidatas, prevalencia {y.mean():.1%}")
""")
md("""
### 2.5.1 Datos faltantes por variable
El faltante de `colesterol_alto` es alto porque incluye a quienes **nunca se midieron el colesterol**: eso es
información, no ruido. Por eso no se eliminan filas; los faltantes se tratan dentro de cada modelo (decisión D2).
""")
code("""
falt = (X.isna().mean() * 100).sort_values(ascending=False).rename("% sin dato").to_frame()
fig, ax = plt.subplots(figsize=(7, 6))
viz.barras_con_error(ax, falt.index, falt["% sin dato"], np.zeros(len(falt)), viz.CATEGORICA[0], formato="{:.1f} %")
ax.set_title("Porcentaje de datos faltantes por variable (desarrollo)")
ax.set_xlabel("% de personas sin dato")
plt.show()
""")
md("### 2.5.2 Diabetes declarada según edad e índice de masa corporal")
code("""
edades = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
pe = y.groupby(X["edad_grupo"]).mean()
pi = y.groupby(pd.cut(X["imc"], [0, 18.5, 25, 30, 35, 40, 100],
                      labels=["<18,5", "18,5-25", "25-30", "30-35", "35-40", "40+"], right=False), observed=True).mean()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
a1.plot(range(len(pe)), pe.values * 100, marker="o", markersize=6, color=viz.CATEGORICA[0])
a1.set_xticks(range(len(pe)), edades[:len(pe)], rotation=45)
a1.set_title("Por grupo de edad"); a1.set_ylabel("% con diabetes declarada")
viz.barras_con_error(a2, list(pi.index), pi.values * 100, np.zeros(len(pi)), viz.CATEGORICA[0], formato="{:.1f} %")
a2.set_title("Por índice de masa corporal"); a2.set_xlabel("% con diabetes declarada")
plt.tight_layout(); plt.show()
""")
md("""
**Lectura:** la diabetes declarada sube con la edad (de 1 % entre 18 y 24 años a más de 22 % entre 70 y 79) y con el
IMC. Son los dos factores más fuertes del modelo.

### 2.5.3 Diabetes declarada según factores de sí o no
""")
code("""
filas = []
for v in ["hipertension", "colesterol_alto", "actividad_fisica", "alcohol_elevado", "frutas_diarias", "verduras_diarias"]:
    g = y.groupby(X[v]).mean()
    filas.append({"Variable": v, "% si responde sí": 100 * g.get(1.0), "% si responde no": 100 * g.get(0.0)})
t = pd.DataFrame(filas)
fig, ax = plt.subplots(figsize=(8, 4))
yy = np.arange(len(t))
ax.barh(yy - 0.2, t["% si responde sí"], height=0.38, color=viz.CATEGORICA[0], label="Sí")
ax.barh(yy + 0.2, t["% si responde no"], height=0.38, color=viz.CATEGORICA[1], label="No")
ax.set_yticks(yy, t.Variable); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("% con diabetes declarada"); ax.set_title("Diabetes declarada según cada factor"); ax.legend()
plt.show()
t.round(1)
""")
md("""
**Lectura:** la presión alta multiplica por 4,5 la proporción de diabetes declarada (25,0 % frente a 5,5 %). El
**consumo elevado de alcohol** aparece asociado a *menos* diabetes: en una encuesta transversal eso no significa que
proteja; es probable que quienes enferman reduzcan el consumo. Por eso la aplicación nunca lo muestra como factor
protector.
""")

# =====================================================================================================================
md("""
---
# Fase 3 · Preparación de los datos

**TRIPOD+AI:** predictores, codificación, faltantes y variables excluidas. **Decisiones:** D2, D9 y D10.

## 3.1 Grupos anidados de variables
Para medir cuánto aporta cada bloque de preguntas se comparan grupos en los que cada uno contiene al anterior
(6 → 10 → 13 → 21). `M-desplegado` es el grupo que se publica: las 10 variables de riesgo más accidente
cerebrovascular, cardiopatía y nivel educativo (13 en total).
""")
code("""
from src.config import grupos, variables

g = grupos()
pd.DataFrame([{"Grupo": k, "N.º de variables": len(v), "Variables": ", ".join(v)} for k, v in g.items()])
""")
md("""
## 3.2 Variables excluidas por fuga de información
Estas preguntas solo se hacen a personas que **ya tienen** diabetes (uso de insulina, controles de glucosa, etc.).
Usarlas sería darle la respuesta al modelo, así que nunca son predictores.
""")
code("""print("Excluidas por fuga:", ", ".join(variables()["fuga"]["excluidas"]))""")

# =====================================================================================================================
md("""
---
# Fase 4 · Modelado

**TRIPOD+AI:** métodos, modelos, búsqueda de hiperparámetros, desbalance y calibración.
**Decisiones:** D3, D5, D6, D9 y D10.

Se comparan cuatro modelos de complejidad creciente: un **clasificador base** (siempre dice la prevalencia), la
**regresión logística** (lineal e interpretable), **Random Forest** (promedio de muchos árboles) y **XGBoost** (árboles
que se corrigen unos a otros). Todos los resultados de esta fase son de validación cruzada sobre desarrollo.

## 4.1 Línea base
Antes de probar modelos complejos se mide qué tan bien lo hace uno simple. Resultado de `src.experiments.m3_linea_base`.
""")
code("""
lb = pd.read_csv(REP / "m3_linea_base.csv")
tabla(lb[["grupo", "modelo", "ap", "ap_de", "auroc", "brier", "pendiente", "intercepto"]])
""")
code("""
lr = lb[lb.modelo == "logistica"].reset_index(drop=True)
prev = lb.loc[lb.modelo == "dummy", "ap"].mean()
fig, ax = plt.subplots(figsize=(8, 3.5))
viz.barras_con_error(ax, lr.grupo, lr.ap, lr.ap_de, [viz.GRUPO_COLOR[g] for g in lr.grupo],
                     referencia=prev, texto_referencia="prevalencia (clasificador base)")
ax.set_title("Regresión logística: AP por grupo de variables")
ax.set_xlabel("AP (media de 5 partes)")
plt.show()
""")
md("""
**Lectura:** la regresión logística ya casi triplica al clasificador base (AP 0,36 frente a 0,13) y está bien
calibrada (pendiente ≈ 1). Pasar de 6 a 10 variables casi no mejora; el salto grande aparece con 21 variables, que
incluyen preguntas que pueden ser consecuencia de la diabetes (hipótesis H2, sección 4.3).
""")
code("""
fig, ax = plt.subplots(figsize=(5.5, 5))
for g_, color in [("M-risk", viz.GRUPO_COLOR["M-risk"]), ("M-full", viz.GRUPO_COLOR["M-full"])]:
    o = pd.read_parquet(OOF / f"m3_logistica_{g_}.parquet")
    viz.curva_calibracion(ax, o.y, o.oof, g_, color)
ax.set_title("Regresión logística: curva de calibración"); ax.legend()
plt.show()
""")
md("""
Si la curva sigue la diagonal, la probabilidad que da el modelo coincide con lo que ocurre en la realidad.

## 4.2 Búsqueda de hiperparámetros
Cada modelo se ajustó con búsqueda aleatoria y validación cruzada, optimizando la pérdida logarítmica (decisión D5).
Resultado de `src.experiments.m4_busqueda`.
""")
code("""
mp = json.loads((REP / "m4_mejores_parametros.json").read_text(encoding="utf-8"))
filas = []
for modelo, gs in mp.items():
    for grupo, v in gs.items():
        params = ", ".join(f"{k}={round(x, 4) if isinstance(x, float) else x}" for k, x in v["params"].items())
        filas.append({"Modelo": MODELOS[modelo], "Grupo": grupo, "AP": v["ap"], "Pérdida log.": v["log_loss"],
                      "Hiperparámetros elegidos": params})
pd.DataFrame(filas).round(4)
""")
md("""
## 4.3 Ablación: los tres modelos en todos los grupos de variables
Resultado de `src.experiments.m4_ablacion`.
""")
code("""
ab = pd.read_csv(REP / "m4_ablacion.csv")
orden = ["M-core", "M-risk", "M-clin", "M-full-sin-consecuencias", "M-full"]
modelos = ["logistica", "random_forest", "xgboost"]
fig, ax = plt.subplots(figsize=(9, 5))
ancho = 0.26
for i, mo in enumerate(modelos):
    d = ab[ab.modelo == mo].set_index("grupo").loc[orden]
    yy = np.arange(len(orden)) + (i - 1) * ancho
    ax.barh(yy, d.ap, xerr=d.ap_de, height=ancho - 0.03, color=viz.MODELO_COLOR[mo], label=MODELOS[mo],
            error_kw={"ecolor": viz.TEXTO_2, "linewidth": 1})
ax.set_yticks(np.arange(len(orden)), orden); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("AP (media de 5 partes)"); ax.set_title("AP por modelo y grupo de variables")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
plt.show()
ab.pivot(index="grupo", columns="modelo", values="ap").loc[orden].rename(columns=MODELOS).round(4)
""")
md("""
**Lectura:** en todos los grupos el orden es el mismo: XGBoost ≥ Random Forest > regresión logística. Que la ventaja
se repita con cualquier conjunto de variables indica que no es casualidad.

### Hipótesis H2: ¿de dónde viene la ventaja de las 21 variables?
Se compara la ganancia de pasar de 10 a 21 variables con la ganancia que queda al quitar salud general, días de mala
salud física y dificultad para caminar, tres preguntas que pueden empeorar **por** la diabetes.
""")
code("""
filas = []
for mo in modelos:
    d = ab[ab.modelo == mo].set_index("grupo")
    total = d.loc["M-full", "ap"] - d.loc["M-risk", "ap"]
    sin3 = d.loc["M-full-sin-consecuencias", "ap"] - d.loc["M-risk", "ap"]
    filas.append({"Modelo": MODELOS[mo], "Ganancia total de AP (10 → 21)": total, "Ganancia sin esas 3": sin3,
                  "% explicado por las 3": 100 * (total - sin3) / total})
pd.DataFrame(filas).round(3)
""")
md("""
**Lectura:** esas 3 preguntas explican más de la mitad (54–56 %) de la ventaja de usar 21 variables. Esa parte de la
mejora es aparente: el modelo “ve” que la persona ya está enferma. **H2 se confirma**, y por eso no se usan.

## 4.4 Importancia de las variables
Cuánto cae la AP si se desordena cada variable (importancia por permutación), y la contribución de cada variable a
cada persona (SHAP). Ninguna de las dos mide causalidad: describen cómo calcula el modelo.
""")
code("""
imp = pd.read_csv(REP / "m4_importancia_permutacion.csv")
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, g_ in zip(axs, ["M-risk", "M-full"]):
    d = imp[(imp.grupo == g_) & (imp.modelo == "xgboost")].sort_values("caida_ap", ascending=False)
    viz.barras_con_error(ax, d.variable, d.caida_ap, d.caida_ap_de, viz.MODELO_COLOR["xgboost"])
    ax.set_title(f"XGBoost · {g_}"); ax.set_xlabel("Caída de la AP al desordenar la variable")
plt.tight_layout(); plt.show()
""")
code("""display(Image(filename=str(REP / "figuras" / "m4_shap_xgboost_M-risk.png"), width=650))""")
md("""
**Lectura:** edad, hipertensión e IMC son las variables que más pesan. En el gráfico SHAP cada punto es una persona;
a la derecha, la variable sube la estimación, y el color indica si el valor es alto (rojo) o bajo (azul).

## 4.5 Experimento de balanceo de clases (hipótesis H3)
Solo 13 % de las personas tiene diabetes. Muchos trabajos “equilibran” las clases; aquí se prueba si eso ayuda.
Mismo modelo y variables en 4 condiciones: sin corrección, pesos de clase, sobremuestreo aleatorio y SMOTE-NC.
""")
code("""
b = pd.read_csv(REP / "m5_balanceo.csv")
tabla(b[["modelo", "condicion", "ap", "auroc", "prob_media", "prevalencia_real", "pendiente", "intercepto", "brier"]])
""")
code("""
cond = ["sin_correccion", "pesos_de_clase", "sobremuestreo_aleatorio", "smote_nc"]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), sharex=True)
for ax, mo in zip(axs, ["logistica", "xgboost"]):
    d = b[b.modelo == mo].set_index("condicion").loc[cond]
    viz.barras_con_error(ax, cond, d.prob_media * 100, d.prob_media_de * 100, viz.MODELO_COLOR[mo], formato="{:.1f} %",
                         referencia=d.prevalencia_real.iloc[0] * 100, texto_referencia="prevalencia real")
    ax.set_title(MODELOS[mo]); ax.set_xlabel("Probabilidad media que mostraría el modelo (%)")
plt.tight_layout(); plt.show()
""")
md("""
**Lectura:** el balanceo **no mejora la AP** (0,390 sin corrección frente a 0,370–0,390 con balanceo) y **triplica
la probabilidad media** (de 13 % a 32–40 %). Es decir, haría creer a las personas que su riesgo es tres veces mayor.
**H3 se confirma**: se entrena con la distribución real (decisión D3).

## 4.6 Calibración: cuatro métodos para cada modelo
Ya con las 13 variables del modelo publicado, se compara no calibrar con tres calibradores (Platt, isotónica y
Venn-Abers), con validación cruzada **anidada**: el calibrador nunca se evalúa con los datos que lo ajustaron.
Resultado de `src.experiments.m6_calibracion`.
""")
code("""
cal = pd.read_csv(REP / "m6_calibracion.csv")
tabla(cal[["modelo", "metodo", "ap", "auroc", "brier", "log_loss", "pendiente", "intercepto", "cumple_calibracion"]], 4)
""")
md("""
**Lectura:** Random Forest sin calibrar no cumple el requisito (pendiente 1,10). Con el método de Platt los tres
modelos quedan calibrados sin perder AP; la isotónica y Venn-Abers bajan un poco la AP. Por eso se usa Platt
(decisión D6), y Venn-Abers solo para calcular el margen de error que se muestra en la web.

## 4.7 Comparación final de todos los modelos (13 variables, calibrados con Platt)
Esta es la tabla que decide el modelo. Primero, las medidas que no dependen de un corte:
""")
code("""
dummy = lb[lb.modelo == "dummy"].iloc[0]
p0_ = sel["prevalencia"]["cruda"]
filas = [{"modelo": "dummy", "ap": dummy.ap, "auroc": dummy.auroc, "brier": dummy.brier, "bss": 0.0,
          "log_loss": -(p0_ * np.log(p0_) + (1 - p0_) * np.log(1 - p0_)), "pendiente": np.nan, "intercepto": np.nan}]
platt = cal[cal.metodo == "platt"]
for _, r in platt.iterrows():
    filas.append({k: r[k] for k in ["modelo", "ap", "auroc", "brier", "bss", "log_loss", "pendiente", "intercepto"]})
comparacion = pd.DataFrame(filas)
tabla(comparacion, 4)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
colores = [viz.REFERENCIA] + [viz.MODELO_COLOR[m] for m in platt.modelo]
nombres = [MODELOS[m] for m in comparacion.modelo]
for ax, met, titulo in [(axs[0], "ap", "AP (más alto es mejor)"), (axs[1], "auroc", "AUROC (más alto es mejor)")]:
    viz.barras_con_error(ax, nombres, comparacion[met], np.zeros(len(comparacion)), colores)
    ax.set_title(titulo)
plt.tight_layout(); plt.show()
""")
md("""
Después, las medidas de cada modelo **en sus propios cortes**: el corte bajo de cada modelo se elige para que marque
al 90 % de las personas con diabetes, y el alto para dejar fuera al 90 % de las personas sin diabetes. Así los tres
se comparan en las mismas condiciones.
""")
code("""
filas = []
for mo in ["logistica", "random_forest", "xgboost"]:
    o = pd.read_parquet(OOF / f"m6_{mo}.parquet")
    y_, p_ = o.y.values, o.p_platt.values
    bajo = np.quantile(p_[y_ == 1], 0.10)          # sensibilidad de 90 %
    alto = np.quantile(p_[y_ == 0], 0.90)          # especificidad de 90 %
    for nombre, c in [("bajo", bajo), ("alto", alto)]:
        filas.append({"Modelo": MODELOS[mo], "Tipo de corte": nombre, **en_corte(y_, p_, c)})
pd.DataFrame(filas).rename(columns={"Corte": "Valor del corte"}).round(3)
""")
md("""
**Lectura y elección del modelo:**
- Los tres modelos superan con claridad al clasificador base (AP 0,133).
- **XGBoost tiene la mejor AP (0,408) y el mejor AUROC (0,822)**, con Random Forest muy cerca (0,405 y 0,820) y la
  regresión logística detrás (0,374 y 0,812). También tiene el menor Brier y la menor pérdida logarítmica.
- En los cortes, con la misma sensibilidad o especificidad, XGBoost es el más preciso: en el corte alto, 41,5 % de los
  marcados tiene diabetes, frente a 41,2 % de Random Forest y 39,7 % de la regresión logística (F1 0,437, 0,433 y 0,411).
- Los tres cumplen la calibración con Platt. Siguiendo el criterio fijado de antemano (la mayor AP entre los
  calibrados), **se elige XGBoost**. La diferencia con Random Forest es pequeña, y así se reporta.

## 4.8 Modelo seleccionado
""")
code("""
print(f"Modelo: {MODELOS[sel['modelo']]} | grupo: {sel['grupo']} | calibración: {sel['metodo_calibracion']}")
pd.Series(sel["metricas_cv"]).rename(NOMBRES).to_frame("Validación cruzada").round(4)
""")
code("""
o = pd.read_parquet(OOF / f"m6_{sel['modelo']}.parquet")
fig, ax = plt.subplots(figsize=(5.5, 5))
viz.curva_calibracion(ax, o.y, o["p_sin_calibrar"], "Sin calibrar", viz.CATEGORICA[1])
viz.curva_calibracion(ax, o.y, o["p_platt"], "Calibrado con Platt", viz.CATEGORICA[0])
ax.set_title("XGBoost · 13 variables: curva de calibración"); ax.legend(); plt.show()
""")
md("""
### Cómo se llegó a 13 variables (decisiones D9 y D10)
- **D9 (de 10 a 12):** a las 10 variables de riesgo se agregaron accidente cerebrovascular e infarto o cardiopatía.
  Suben la AP de 0,391 a 0,404 sin perder calibración. Contrapartida: su relación con la diabetes va en los dos
  sentidos (factor de riesgo y complicación), y se declara como limitación.
- **D10 (de 12 a 13):** el análisis de sensibilidad (sección 5b) mostró que el modelo subestimaba el riesgo en personas
  con menos estudios. Agregar el nivel educativo corrige ese sesgo con una sola pregunta, no sensible y trasladable a
  Ecuador. Los ingresos quedan fuera: sus tramos en dólares no son comparables en el tiempo ni en otro país.
""")

# =====================================================================================================================
md("""
---
# Fase 5 · Evaluación en el desarrollo

**TRIPOD+AI:** rendimiento, utilidad clínica y umbrales. **Decisiones:** D7, D8 y D13.

## 5.1 Los dos cortes y los tres niveles de resultado
En lugar de un solo umbral, el sistema usa dos cortes (decisión D7):
- **Bajo:** por debajo del corte bajo, elegido para conservar una sensibilidad de 90 %.
- **Elevado:** desde el corte alto, elegido para alcanzar una especificidad de 90 %.
- **No concluyente:** entre ambos cortes, o cuando el margen de error de Venn-Abers cruza un corte o mide más de
  5 puntos porcentuales (decisión D13).
""")
code("""
print(f"Corte bajo: {sel['umbral_bajo']:.4f} → sensibilidad {sel['sens_espec_umbral_bajo'][0]:.3f}")
print(f"Corte alto: {sel['umbral_alto']:.4f} → especificidad {sel['sens_espec_umbral_alto'][1]:.3f}")
o = pd.read_parquet(OOF / "m6_xgboost.parquet")
niveles(o.y, o.p_platt, sel["umbral_bajo"], sel["umbral_alto"], o.p0, o.p1)
""")
md("""
**Lectura:** la mitad de las personas (49,4 %) queda en nivel bajo, y solo 2,7 % de ellas tiene diabetes declarada.
En el nivel elevado (14,8 % de las personas) la proporción sube a 41,5 %, tres veces la prevalencia general.

## 5.2 Curva de decisión (beneficio neto)
El modelo es útil en los umbrales donde su línea queda por encima de *examinar a todos* y de *no examinar a nadie*.
""")
code("""
cd = pd.read_csv(REP / "m6_curva_decision.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
viz.curva_decision(ax, cd, etiqueta=MODELOS[sel["modelo"]])
for t_ in [sel["umbral_bajo"], sel["umbral_alto"]]:
    ax.axvline(t_, color=viz.REFERENCIA, linewidth=1, linestyle=":")
ax.set_title("Curva de decisión (desarrollo, predicciones fuera de muestra)"); plt.show()
""")
md("""
## 5.3 Población de referencia de la probabilidad (decisión D8)
Si la **media ponderada** de las probabilidades coincide con la **prevalencia ponderada**, el modelo ya representa bien
a la población de Estados Unidos y no hace falta corregir su probabilidad.
""")
code("""
pd.Series(sel["prevalencia"]).rename({"cruda": "Prevalencia cruda", "ponderada": "Prevalencia ponderada",
                                      "media_ponderada_de_probabilidades": "Probabilidad media ponderada"}).to_frame("Valor").round(4)
""")
md("""
## 5.4 Hipótesis H1: ¿13 variables rinden casi como 21?
Beneficio neto del modelo publicado (13 variables) frente al de 21 variables, en los umbrales de interés.
""")
code("""
from src.eval.decision import beneficio_neto

d13 = pd.read_parquet(OOF / "m6_xgboost.parquet")
d21 = pd.read_parquet(OOF / "m4_xgboost_M-full.parquet")
h1 = pd.DataFrame([{"Umbral": t_, "13 variables (publicado)": beneficio_neto(d13.y, d13.p_platt, t_),
                    "21 variables": beneficio_neto(d21.y, d21.oof, t_)} for t_ in [0.05, 0.10, 0.15, 0.20]])
h1["Diferencia"] = h1["21 variables"] - h1["13 variables (publicado)"]
h1.round(4)
""")
md("""
## 5.5 Estado de las hipótesis

| Hipótesis | Resultado |
|---|---|
| H1 · pocas preguntas bastan | Diferencia pequeña y constante a favor de 21 variables: 0,3 a 0,6 casos netos por cada 100 personas. Como no se fijó un margen de equivalencia, se reporta como diferencia pequeña, no como equivalencia demostrada |
| H2 · fuga conceptual | **Confirmada:** 3 preguntas posiblemente consecuencia de la diabetes explican el 54–56 % de la ventaja de 21 variables |
| H3 · balanceo | **Confirmada:** no mejora la AP y eleva la probabilidad media de 13 % a cerca de 39 % |
| H4 · gradiente de prediabetes | **Confirmada** en la prueba 2015 (0,110 < 0,225 < 0,288) y en 2025 (0,111 < 0,214 < 0,269); ver 5a.6 y 5b.4 |
""")

# =====================================================================================================================
md("""
---
# Fase 5a · Evaluación final en el conjunto de prueba (BRFSS 2015)

**TRIPOD+AI:** rendimiento en datos no usados, con intervalos de confianza; calibración; utilidad clínica; equidad.

El 15 % de la cohorte (64.404 personas) quedó **sellado** desde la Fase 2 y no se usó para elegir nada. Se abrió **una
sola vez**, con el modelo ya congelado; la apertura quedó registrada y el script se niega a correr otra vez. Este
cuaderno usa las predicciones que se guardaron en esa única ejecución (`src.validacion.prueba_2015`).

## 5a.1 Registro de la apertura y resumen
""")
code("""
print((REP / "acceso_prueba.log").read_text(encoding="utf-8"))
pr = json.loads((REP / "prueba_2015_resultados.json").read_text(encoding="utf-8"))
print(f"Prueba 2015: {pr['n']:,} personas | {pr['positivos']:,} con diabetes declarada | "
      f"cumple calibración: {pr['metricas']['cumple_calibracion']}")
pd.read_csv(REP / "prueba_2015_comparacion.csv").rename(columns={"metrica": "Métrica", "desarrollo_cv": "Desarrollo (VC)",
    "prueba_2015": "Prueba 2015", "externa_2025": "BRFSS 2025 (sin ajuste)"}).replace({"Métrica": NOMBRES}).round(4)
""")
md("""
## 5a.2 Métricas con intervalo de confianza del 95 %
Remuestreo *bootstrap* (1000 repeticiones): el intervalo indica cuánto podría variar cada métrica con otra muestra del
mismo tamaño.
""")
code("""
pd.read_csv(REP / "prueba_2015_metricas_ic95.csv").rename(columns={"metrica": "Métrica", "valor": "Valor",
    "ic95_inferior": "IC 95 % inferior", "ic95_superior": "IC 95 % superior"}).replace({"Métrica": NOMBRES}).round(4)
""")
md("## 5a.3 Calibración: desarrollo frente a prueba")
code("""
pp = pd.read_parquet(RAIZ / "data" / "processed" / "prueba_2015_predicciones.parquet")
fig, ax = plt.subplots(figsize=(5.5, 5))
viz.curva_calibracion(ax, o.y, o.p_platt, "Desarrollo 2015 (validación cruzada)", viz.CATEGORICA[0])
viz.curva_calibracion(ax, pp.y, pp.p, "Prueba 2015", viz.CATEGORICA[2])
ax.set_title("Curva de calibración"); ax.legend(); plt.show()
""")
md("""
## 5a.4 Cortes y niveles en la prueba
Los cortes se fijaron en desarrollo y aquí **no se recalculan**. Los niveles se muestran con la regla publicada
(D13), calculados con las predicciones guardadas.
""")
code("""
pd.DataFrame(pr["cortes"]).T.rename(columns={"umbral": "Corte", "precision": "Precisión (precision)", "recall": "Sensibilidad (recall)",
    "f1": "F1", "especificidad": "Especificidad", "vpn": "VPN", "marcados": "Proporción marcada"}).round(3)
""")
code("""niveles(pp.y, pp.p, sel["umbral_bajo"], sel["umbral_alto"])""")
md("## 5a.5 Curva de decisión en la prueba")
code("""
cdp = pd.read_csv(REP / "prueba_2015_curva_decision.csv")
fig, ax = plt.subplots(figsize=(6.5, 4.5))
viz.curva_decision(ax, cdp, viz.CATEGORICA[2], "Modelo publicado (prueba 2015)")
ax.set_title("Beneficio neto en el conjunto de prueba"); plt.show()
""")
md("""
## 5a.6 Hipótesis H4: el grupo de prediabetes (nunca usado para entrenar)
Si el modelo capta un gradiente de alteración de la glucosa, la prediabetes debe quedar entre los otros dos grupos.
""")
code("""pd.Series(pr["sonda_prediabetes"], name="Probabilidad media").rename(lambda k: k.replace("_", " ")).to_frame().round(3)""")
md("""
## 5a.7 Equidad por subgrupos
Educación: 1 = sin secundaria completa, 2 = secundaria, 3 = algo de universidad, 4 = universidad completa.
Ingresos: 1 = menos de 15.000 USD, 2 = 15.000–25.000, 3 = 25.000–35.000, 4 = 35.000–50.000, 5 = 50.000 o más.
Un **intercepto positivo** significa que el modelo **subestima** en ese grupo.
""")
code("""tabla(pd.read_csv(REP / "prueba_2015_equidad.csv").rename(columns={"dimension": "Dimensión", "n": "Personas", "prevalencia": "Prevalencia"}))""")
md("""
## Lectura de la evaluación final
- **El modelo generaliza a personas que nunca vio:** AP 0,407 (IC 95 %: 0,396–0,418) y AUROC 0,823 (0,819–0,828),
  prácticamente iguales a la validación cruzada (0,408 y 0,822). No hay señales de sobreajuste.
- **Cumple el requisito de calibración:** pendiente 1,014 (0,992–1,039) e intercepto −0,003 (−0,029 a 0,023).
- **Los cortes se sostienen:** el corte bajo conserva una sensibilidad de 0,907 (VPN 0,975) y el alto una
  especificidad de 0,899.
- **Niveles:** 49,2 % de las personas queda en nivel bajo (2,5 % con diabetes declarada), 35,9 % en no concluyente
  (16,5 %) y 14,9 % en elevado (41,3 %).
- **H4 se confirma:** prediabetes (0,225) queda entre sin diagnóstico (0,110) y diabetes (0,288).
- **Equidad:** la calibración es pareja por sexo, edad y educación (|intercepto| ≤ 0,05). Por **ingresos** el modelo
  subestima en los tramos más bajos (+0,26) y sobreestima en el más alto (−0,17). Se declara como limitación.
""")

# =====================================================================================================================
md("""
---
# Fase 5b · Validación externa temporal (BRFSS 2025)

**TRIPOD+AI:** validación externa, rendimiento y calibración en otra población, equidad.

El modelo congelado se aplica **sin cambios** a la encuesta BRFSS 2025, diez años después de los datos de
entrenamiento. Antes se verificó que las variables del archivo 2025 coinciden con su libro de códigos oficial
(62 categorías, ninguna diferencia). Resultado de `src.validacion.externa_2025`.

## 5b.1 Métricas 2015 frente a 2025
""")
code("""
v = json.loads((REP / "v2025_resultados.json").read_text(encoding="utf-8"))
dev = sel["metricas_cv"]
t = pd.DataFrame([(NOMBRES[k], dev.get(k), v["metricas"][k]) for k in ["ap", "auroc", "brier", "log_loss", "pendiente", "intercepto"]],
                 columns=["Métrica", "Desarrollo 2015", "Validación 2025"])
print(f"2025: {v['n_modelo']:,} personas | prevalencia {v['metricas']['prevalencia']:.1%} (desarrollo: 13,3 %)")
t.round(4)
""")
md("## 5b.2 Calibración: 2015 frente a 2025")
code("""
p25 = pd.read_parquet(RAIZ / "data" / "processed" / "v2025_predicciones.parquet")
fig, ax = plt.subplots(figsize=(5.5, 5))
viz.curva_calibracion(ax, o.y, o.p_platt, "Desarrollo 2015", viz.CATEGORICA[0])
viz.curva_calibracion(ax, p25.y, p25.p, "Validación 2025", viz.CATEGORICA[1])
ax.set_title("Curva de calibración"); ax.legend(); plt.show()
""")
md("## 5b.3 Cortes y niveles en 2025 (cortes de 2015, sin ajuste)")
code("""
pd.DataFrame(v["cortes"]).T.rename(columns={"umbral": "Corte", "precision": "Precisión (precision)", "recall": "Sensibilidad (recall)",
    "f1": "F1", "especificidad": "Especificidad", "vpn": "VPN", "marcados": "Proporción marcada"}).round(3)
""")
code("""niveles(p25.y, p25.p, sel["umbral_bajo"], sel["umbral_alto"])""")
md("## 5b.4 Hipótesis H4 en 2025")
code("""pd.Series(v["sonda_prediabetes"], name="Probabilidad media").rename(lambda k: k.replace("_", " ")).to_frame().round(3)""")
md("""
## 5b.5 Equidad por subgrupos en 2025
Ingresos 2025: 1 = menos de 15.000 USD … 7 = 200.000 o más; educación: 1 = sin bachillerato … 4 = universidad.
""")
code("""tabla(pd.read_csv(REP / "v2025_equidad.csv").rename(columns={"dimension": "Dimensión", "n": "Personas", "prevalencia": "Prevalencia"}))""")
md("""
## Lectura de la validación externa
- **La discriminación se mantiene** diez años después: AUROC 0,803 (0,822 en desarrollo). Los cortes conservan su
  sensibilidad (0,889) y su especificidad (0,900).
- **La calibración se desplaza:** en 2025 hay más diabetes declarada (15,1 % frente a 13,3 %) y el modelo
  **subestima** (intercepto +0,16; pendiente 0,93). Es lo esperable con el paso del tiempo y se corrige en la Fase 5c.
- **Los niveles siguen ordenados:** 3,5 % de diabetes declarada en el nivel bajo, 19,5 % en el no concluyente y
  42,1 % en el elevado.
- **H4 se confirma en 2025:** prediabetes (0,214) queda entre sin diagnóstico (0,111) y diabetes (0,269).
- **Equidad:** con el nivel educativo como variable (D10), el desfase por educación es parejo. Persiste un gradiente
  por **ingresos**, que se declara como limitación.

## 5b.6 Análisis de sensibilidad: ¿y si el modelo usara ingresos y educación?
No cambia el modelo publicado. Se compara el XGBoost de 12 variables con uno de 13 (más educación) y uno de 14 (más
educación e ingresos). Resultado de `src.experiments.sensibilidad_socioeconomica`.
""")
code("""
sg = pd.read_csv(REP / "sensibilidad_socioeconomica_general.csv")
sg[["etapa", "modelo", "ap", "auroc", "brier", "pendiente", "intercepto"]].rename(columns=NOMBRES).rename(columns={"etapa": "Etapa"}).round(4)
""")
code("""
ss = pd.read_csv(REP / "sensibilidad_socioeconomica_subgrupos.csv")
ss.pivot_table(index=["etapa", "dimension", "grupo"], columns="modelo", values="intercepto").round(3)
""")
md("""
**Lectura:** educación e ingresos aportan información que las 12 variables no tienen (la AP sube cerca de 0,01). Solo
con educación (13 variables) desaparece el sesgo por nivel educativo y se reduce en parte el de ingresos. Los ingresos
no se incluyen porque están en dólares nominales: con diez años de inflación, las mismas personas caen en tramos más
altos, y en Ecuador esos tramos no tienen equivalente. Esto muestra **asociación**, no causalidad.
""")

# =====================================================================================================================
md("""
---
# Fase 5c · Ajuste del intercepto para 2025 (actualización del modelo)

**TRIPOD+AI:** actualización del modelo, con los datos usados para ajustar y para evaluar. **Decisión:** D11.

En 2025 el modelo ordena bien a las personas, pero **subestima** el riesgo de forma general. La corrección más simple,
suficiente porque la pendiente está en rango, es sumar una constante en la escala logit, **sin reentrenar**:

$$p_{2025} = \\text{sigmoide}\\big(\\text{logit}(p) + \\delta\\big)$$

- La cohorte 2025 se divide en dos mitades: con la mitad **A** se estiman δ y los cortes; con la **B** se evalúa.
- Los cortes se recalculan en A con el mismo criterio de D7 (sensibilidad ≥ 90 % y especificidad ≥ 90 %).
- El orden de las personas no cambia, así que la AP y el AUROC quedan iguales.

Resultado de `src.validacion.recalibracion_2025`.
""")
code("""
rc = json.loads((REP / "r2025_resultados.json").read_text(encoding="utf-8"))
print(f"Mitad A: {rc['n_mitad_a']:,} personas | mitad B: {rc['n_mitad_b']:,} personas")
print(f"delta = {rc['delta']:.3f} (IC 95 %: {rc['delta_ic95'][0]:.3f}–{rc['delta_ic95'][1]:.3f}); "
      f"las odds se multiplican por {rc['factor_de_odds']:.2f}")
print(f"Cortes 2015: {rc['umbral_bajo_2015']:.3f} / {rc['umbral_alto_2015']:.3f}  →  "
      f"cortes 2025: {rc['umbral_bajo_2025']:.3f} / {rc['umbral_alto_2025']:.3f}")
""")
md("## 5c.1 Comparación en la mitad B (no usada para el ajuste)")
code("""pd.read_csv(REP / "r2025_comparacion.csv").set_index("variante").T.round(4)""")
md("## 5c.2 Calibración en 2025 antes y después del ajuste")
code("""
rb = pd.read_parquet(RAIZ / "data" / "processed" / "r2025_predicciones_mitad_b.parquet")
fig, ax = plt.subplots(figsize=(5.5, 5))
viz.curva_calibracion(ax, rb.y, rb.p_original, "2025 sin ajuste", viz.CATEGORICA[1])
viz.curva_calibracion(ax, rb.y, rb.p_ajustada, "2025 con ajuste del intercepto", viz.CATEGORICA[2])
ax.set_title("Curva de calibración (mitad B de 2025)"); ax.legend(); plt.show()
""")
md("## 5c.3 Niveles con el modelo ajustado y los cortes de 2025 (mitad B)")
code("""niveles(rb.y, rb.p_ajustada, rc["umbral_bajo_2025"], rc["umbral_alto_2025"])""")
md("## 5c.4 Equidad: intercepto por subgrupo antes y después del ajuste (mitad B)")
code("""pd.read_csv(REP / "r2025_equidad.csv").round(3)""")
md("""
## Lectura del ajuste
- **El ajuste corrige la subestimación:** el intercepto pasa de +0,164 a +0,004 en datos que no se usaron para
  estimarlo, y la probabilidad media ponderada (12,6 %) queda junto a la prevalencia ponderada (12,8 %).
- **Por qué se recalculan los cortes:** con las probabilidades ajustadas y los cortes de 2015, la especificidad del
  nivel elevado bajaría a 0,873. Con los cortes de 2025 (0,081 y 0,325) se recupera: sensibilidad 0,899 y
  especificidad 0,901.
- **Niveles en 2025:** bajo 46,3 % de las personas (3,3 % con diabetes declarada), no concluyente 39,1 % (19,0 %) y
  elevado 14,6 % (42,2 %).
- **Equidad:** sexo, edad y educación quedan cerca de 0. El **gradiente por ingresos no cambia**, porque el ajuste
  mueve a todos por igual. Sigue como limitación declarada.
""")

# =====================================================================================================================
md("""
---
# Fase 6 · Despliegue

**TRIPOD+AI:** disponibilidad del modelo, instrucciones de uso y ficha del modelo. **Decisiones:** D11, D12 y D13.

## 6.1 Reentrenamiento con el 100 % de los datos de 2015 (decisión D12)
Una vez hecha la evaluación única, el conjunto de prueba ya no tiene que quedar apartado. El modelo se reentrenó con
las 429.360 personas, con el **mismo procedimiento** (mismos hiperparámetros, calibración y criterio de cortes), y se
comprobó que rinde igual. Resultado de `src.experiments.m7_reentrenar_100`.
""")
code("""
m7 = json.loads((REP / "m7_resultados.json").read_text(encoding="utf-8"))
comp = pd.DataFrame({"Modelo con 85 % (evaluado)": sel["metricas_cv"],
                     "Modelo con 100 % (publicado)": {k: m7["metricas_oof_100"][k] for k in sel["metricas_cv"]}})
print(f"Personas de entrenamiento: {m7['n_entrenamiento']:,} | delta para 2025: {m7['delta_2025']:.3f} | "
      f"cortes 2025: {m7['cortes_2025'][0]:.4f} y {m7['cortes_2025'][1]:.4f}")
comp.rename(index=NOMBRES).round(4)
""")
code("""
pd.read_csv(REP / "m7_comparacion_2025_mitad_b.csv").set_index("modelo").T.round(4)
""")
md("""
**Lectura:** el modelo con todos los datos es prácticamente idéntico al evaluado (AP 0,408 en ambos) y, en la mitad B
de 2025, da los mismos resultados con sus cortes (8,1 % y 32,5 %). Usar el 100 % no cambia el desempeño y aprovecha
toda la información disponible.

## 6.2 Artefactos del modelo
| Archivo | Qué es |
|---|---|
| `modelo_final.joblib` | Modelo evaluado una sola vez en la prueba 2015 (85 % de los datos). Queda como evidencia |
| `modelo_final_100.joblib` | El mismo procedimiento con el 100 % de 2015 (D12) |
| `modelo_final_100_2025.joblib` | **Modelo publicado:** el del 100 % con el ajuste del intercepto y los cortes de 2025 (D11 y D13) |
""")
code("""
filas = []
for nombre in ["modelo_final", "modelo_final_100", "modelo_final_100_2025"]:
    meta = json.loads((RAIZ / "artifacts" / f"{nombre}.json").read_text(encoding="utf-8"))
    filas.append({"Artefacto": nombre, "Creado": meta["creado"][:10], "Personas": meta["n_entrenamiento"],
                  "Ajuste del intercepto": meta.get("ajuste_intercepto", 0.0),
                  "Corte bajo": meta.get("umbral_bajo", sel["umbral_bajo"]),
                  "Corte alto": meta.get("umbral_alto", sel["umbral_alto"])})
pd.DataFrame(filas).round(4)
""")
md("""
## 6.3 Ejemplo de uso del modelo publicado
El mismo predictor que usa la API, aplicado a 5 personas del conjunto de desarrollo. `p_inferior` y `p_superior` son
el margen de error de Venn-Abers.
""")
code("""
from src.models.predictor import PredictorDiabetes

pred = PredictorDiabetes.cargar(RAIZ / "artifacts" / "modelo_final_100_2025.joblib")
Xd, _, _ = cargar_desarrollo(sel["grupo"])
muestra = Xd.sample(5, random_state=1)
pred.predecir(muestra).round(4).join(muestra)
""")
md("""
## 6.4 API, aplicación web y pruebas
- La **API REST** (FastAPI, carpeta `api/`) recibe las 13 respuestas, calcula la probabilidad, el nivel, el margen de
  error y los factores que más influyeron (TreeSHAP), y no guarda ningún dato.
- La **aplicación web** está publicada en **https://estimacion-diabetes-brfss.vercel.app** y la documentación de la API
  en https://estimacion-diabetes-brfss.vercel.app/docs.
- **49 pruebas automatizadas** (`python -m pytest`) verifican, entre otras cosas, que la API reproduce exactamente las
  probabilidades del modelo evaluado.

---
# Cobertura de TRIPOD+AI

| Tema de TRIPOD+AI | Dónde | Estado |
|---|---|---|
| Fuente de datos y participantes | Fase 2 | Hecho |
| Definición del resultado | Fases 1 y 2 | Hecho |
| Predictores y faltantes | Fase 3 | Hecho |
| Tamaño de muestra y partición | Fase 2 | Hecho |
| Métodos de desarrollo y ajuste | Fase 4 | Hecho |
| Comparación de modelos | Sección 4.7 | Hecho |
| Calibración y discriminación (interna) | Fases 4, 5 y 5a | Hecho |
| Utilidad clínica (curva de decisión) | Fases 5 y 5a | Hecho |
| Evaluación en el conjunto de prueba (con IC 95 %) | Fase 5a | Hecho |
| Validación externa temporal (BRFSS 2025) | Fase 5b | Hecho |
| Equidad por subgrupos | Fases 5a, 5b y 5c | Hecho |
| Actualización del modelo | Fase 5c y D11 | Hecho |
| Modelo final y disponibilidad | Fase 6 | Hecho |
| Limitaciones | Lecturas de 5a–5c y capítulo 5 de la tesis | Hecho |
| Disponibilidad del código | Repositorio, `README.md` y `docs/decisiones/` | Hecho |
""")

nb = nbf.v4.new_notebook()
nb.cells = CELDAS
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
salida = Path(__file__).parent / "modelado_completo.ipynb"
nbf.write(nb, salida)
print(f"Cuaderno escrito: {salida} ({len(CELDAS)} celdas)")
