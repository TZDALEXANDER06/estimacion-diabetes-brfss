"""Seccion del cuaderno final dedicada al modelo de 18 preguntas (decision D14).

La usa construir_cuaderno_final.py. Las cifras de las lecturas se toman de reports/ al construir el cuaderno, para
que el texto y las tablas digan siempre lo mismo.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REP = Path(__file__).resolve().parents[1] / "reports"


def _c(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _p(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


def agregar(md, code) -> None:
    m8 = json.loads((REP / "m8_resultados.json").read_text(encoding="utf-8"))
    m9 = json.loads((REP / "m9_resultados.json").read_text(encoding="utf-8"))
    tray = json.loads((REP / "m8_busqueda_trayectoria.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(REP / "m9_comparacion_pooled.csv")
    platt = comp[comp.metodo == "platt"].set_index("modelo")
    bal = pd.read_csv(REP / "m9_balanceo.csv").set_index(["modelo", "condicion"])
    pr, de, ex = m9["prueba"], m9["desarrollo"], m9["externa_2025"]
    oof, s25 = m8["metricas_oof_2015"], m8["metricas_2025_sin_ajuste"]
    b_aj = m8["mitad_b"][1]
    niv = {n["nivel"]: n for n in pr["niveles"]}
    imp = pd.read_csv(REP / "m9_importancia_shap.csv")
    top = imp.head(4)
    nombres = {"salud_general": "salud general", "control_colesterol": "última medición del colesterol",
               "imc": "IMC", "edad": "edad", "med_presion": "medicamento para la presión",
               "hipertension": "presión alta", "vacuna_neumonia": "vacuna contra la neumonía"}

    md(f"""
---
# Fase 7 · Versión final: modelo de 18 preguntas (decisión D14)

Las fases 1 a 6 documentan la **primera versión** del modelo (13 preguntas, solo factores de riesgo previos al
diagnóstico). La versión que se publica en la web y que se presenta en la tesis usa **18 preguntas** (15 variables).
Esta fase repite, con esas variables, **el mismo protocolo**: comparación de algoritmos, calibración anidada,
balanceo, cortes, prueba sellada, BRFSS 2025, prediabetes, equidad e interpretabilidad.

**Qué cambia frente a la primera versión.** Además de los factores de riesgo, se aceptan preguntas de **tratamiento y
de control médico** (medicamento para la presión, última medición del colesterol, vacuna contra la neumonía) y otras
que pueden ser **consecuencia** de la enfermedad (salud general, dificultad para caminar, situación laboral). Mejoran
la AP, pero hacen que el modelo reconozca mejor a quien **ya es paciente** que a quien tiene riesgo sin saberlo; esa
limitación se declara.

Resultados de `src.experiments.m8_modelo_18` (modelo con el 100 % y BRFSS 2025) y
`src.experiments.m9_evaluacion_18` (todo lo demás).

## 7.1 Selección de las preguntas: eliminación hacia atrás
Se partió de 42 preguntas (36 variables) y, con validación cruzada **solo en el desarrollo**, se quitó en cada paso la
pregunta que menos aportaba. La curva muestra cuánto se pierde al acortar el formulario.
""")
    code("""
tray = json.loads((REP / "m8_busqueda_trayectoria.json").read_text(encoding="utf-8"))
t = pd.DataFrame([{"Preguntas": x["preguntas"], "AP": x["ap"], "AUROC": x["auroc"]} for x in tray])
t = t.groupby("Preguntas", as_index=False).max().sort_values("Preguntas", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t["Preguntas"], t["AP"], marker="o", color=viz.CATEGORICA[0])
ax.axvline(18, color=viz.CATEGORICA[1], linestyle="--", linewidth=1)
ax.text(18.3, t["AP"].min(), "18 preguntas", color=viz.CATEGORICA[1])
ax.invert_xaxis(); ax.set_xlabel("Número de preguntas"); ax.set_ylabel("AP (validación cruzada)")
ax.set_title("AP al ir quitando preguntas"); plt.show()
t.round(4).head(12)
""")
    ap42 = max(x["ap"] for x in tray if x["preguntas"] == 42)
    md(f"""
**Lectura:** con 42 preguntas la AP era {_c(ap42)}; el modelo final de 18 obtiene {_c(oof["ap"])} en validación
cruzada. Bajar a menos de unas 15 preguntas empieza a costar más. El conjunto final sale de ese tramo de la
trayectoria, **sin la pregunta de ingresos** (tramos en dólares nominales, no comparables entre años ni trasladables a
Ecuador, como en la primera versión).

## 7.2 Comparación de algoritmos con las 15 variables
Mismas 5 particiones del desarrollo para todos; calibración de Platt con validación cruzada anidada.
""")
    code("""
cp = pd.read_csv(REP / "m9_comparacion_pooled.csv")
tabla(cp[cp.metodo.isin(["platt", "sin_calibrar"]) & ~((cp.modelo == "dummy") & (cp.metodo != "sin_calibrar"))]
      [["modelo", "metodo", "ap", "auroc", "brier", "bss", "log_loss", "pendiente", "intercepto", "cumple_calibracion"]], 4)
""")
    md("## 7.3 Cortes de cada modelo (sensibilidad 0,90 y especificidad 0,90)")
    code("""tabla(pd.read_csv(REP / "m9_cortes_modelos.csv"), 3)""")
    md("## 7.4 Métodos de calibración (XGBoost)")
    code("""tabla(cp[cp.modelo == "xgboost"][["modelo", "metodo", "ap", "auroc", "brier", "log_loss", "pendiente", "intercepto"]], 4)""")
    md(f"""
**Lectura:** XGBoost queda primero (AP {_c(platt.loc["xgboost", "ap"])}; AUROC {_c(platt.loc["xgboost", "auroc"])}),
muy cerca de Random Forest (AP {_c(platt.loc["random_forest", "ap"])}) y por delante de la regresión logística
(AP {_c(platt.loc["logistica", "ap"])}). Los tres superan con claridad al clasificador base (0,133). Platt casi no
modifica las probabilidades de XGBoost, que ya salen calibradas.

## 7.5 Experimento de balanceo con las 18 preguntas
""")
    code("""tabla(pd.read_csv(REP / "m9_balanceo.csv")[["modelo", "condicion", "ap", "auroc", "brier", "prob_media", "intercepto"]], 4)""")
    xs, xw = bal.loc[("xgboost", "sin_correccion")], bal.loc[("xgboost", "pesos_de_clase")]
    md(f"""
**Lectura:** igual que en la primera versión, balancear no mejora la AP (XGBoost: {_c(xs["ap"])} sin corrección
frente a {_c(xw["ap"])} con pesos de clase) y sube la probabilidad media de {_p(xs["prob_media"])} a
{_p(xw["prob_media"])}. Se mantiene la decisión D3: el modelo se entrena sin balanceo.

## 7.6 Evaluación única en el conjunto de prueba sellado
El modelo se congeló con el desarrollo (85 %) y se aplicó **una sola vez** a las {f"{pr['n']:,}".replace(",", ".")} personas de prueba. La
búsqueda de preguntas y de hiperparámetros se hizo solo con el desarrollo, así que la prueba no intervino en el diseño.
""")
    code("""
m9 = json.loads((REP / "m9_resultados.json").read_text(encoding="utf-8"))
ic = pd.read_csv(REP / "m9_prueba_ic95.csv")
ic.insert(1, "Valor", [m9["prueba"]["metricas"][m] for m in ic.metrica])
ic.rename(columns={"metrica": "Métrica", "ic95_inferior": "IC 95 % inferior", "ic95_superior": "IC 95 % superior"}).replace({"Métrica": NOMBRES}).round(4)
""")
    code("""
pd.DataFrame({"Corte bajo": m9["prueba"]["bajo"], "Corte alto": m9["prueba"]["alto"]}).round(3)
""")
    code("""pd.DataFrame(m9["prueba"]["niveles"]).round(3)""")
    code("""
cc = pd.read_csv(REP / "m9_curvas_calibracion.csv")
fig, ax = plt.subplots(figsize=(5.5, 5))
for (nombre, g), color in zip(cc.groupby("conjunto", sort=False), viz.CATEGORICA):
    ax.plot(g.prob_media, g.observado, marker="o", color=color, label=nombre.replace("_", " "))
ax.plot([0, .7], [0, .7], "--", color=viz.REFERENCIA, linewidth=1)
ax.set_xlabel("Probabilidad estimada (media del decil)"); ax.set_ylabel("Proporción observada")
ax.set_title("Curvas de calibración"); ax.legend(); plt.show()
""")
    code("""
cdp = pd.read_csv(REP / "m9_curva_decision_prueba.csv")
fig, ax = plt.subplots(figsize=(6.5, 4.5))
viz.curva_decision(ax, cdp, viz.CATEGORICA[2], "Modelo de 18 preguntas (prueba 2015)")
ax.set_title("Beneficio neto en el conjunto de prueba"); plt.show()
""")
    pm = pr["metricas"]
    pre = pr["prediabetes"]
    md(f"""
**Lectura:** en la prueba el modelo obtiene AP {_c(pm["ap"])} y AUROC {_c(pm["auroc"])}, igual que en la validación
cruzada; la calibración cumple el requisito (pendiente {_c(pm["pendiente"])}, intercepto {_c(pm["intercepto"])}). El
corte bajo conserva una sensibilidad de {_c(pr["bajo"]["recall"])} y el alto una especificidad de
{_c(pr["alto"]["especificidad"])}. Niveles: bajo {_p(niv["bajo"]["porcentaje"])} de las personas
({_p(niv["bajo"]["prevalencia_observada"])} con diabetes), intermedio {_p(niv["no_concluyente"]["porcentaje"])}
({_p(niv["no_concluyente"]["prevalencia_observada"])}) y elevado {_p(niv["elevado"]["porcentaje"])}
({_p(niv["elevado"]["prevalencia_observada"])}). **H4:** la prediabetes ({_c(pre["prediabetes"])}) queda entre sin
diagnóstico ({_c(pre["sin_diagnostico"])}) y diabetes ({_c(pre["diabetes"])}).

## 7.7 Equidad por subgrupos (prueba 2015 y mitad B de 2025)
Un intercepto positivo indica que el modelo subestima en ese grupo.
""")
    code("""tabla(pd.read_csv(REP / "m9_equidad_prueba.csv"), 3)""")
    code("""tabla(pd.read_csv(REP / "m9_equidad_2025_mitad_b.csv"), 3)""")
    md("""
## 7.8 BRFSS 2025: modelo final (100 %) sin ajuste y con ajuste del intercepto
""")
    code("""
m8 = json.loads((REP / "m8_resultados.json").read_text(encoding="utf-8"))
print(f"delta = {m8['delta_2025']:.4f} | cortes 2025: {m8['cortes_2025'][0]:.4f} y {m8['cortes_2025'][1]:.4f}")
pd.DataFrame(m8["mitad_b"]).set_index("variante").T.round(4)
""")
    code("""pd.DataFrame(m9["externa_2025"]["niveles_mitad_b_ajustado"]).round(3)""")
    md(f"""
**Lectura:** diez años después el modelo conserva su discriminación (AP {_c(s25["ap"])}; AUROC {_c(s25["auroc"])};
pendiente {_c(s25["pendiente"])}). Como la diabetes declarada sube a 15,1 %, el intercepto queda en
{_c(s25["intercepto"])}; el ajuste (δ = {_c(m8["delta_2025"])}) lo lleva a {_c(b_aj["intercepto"])} en la mitad B,
y con los cortes de 2025 ({_p(m8["cortes_2025"][0])} y {_p(m8["cortes_2025"][1])}) la sensibilidad del corte bajo es
{_c(b_aj["sensibilidad_bajo"])} y la especificidad del alto {_c(b_aj["especificidad_alto"])}.

## 7.9 Interpretabilidad: importancia SHAP del modelo final
""")
    code("""
imp = pd.read_csv(REP / "m9_importancia_shap.csv")
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.variable[::-1], imp.shap_medio_abs[::-1], color=viz.CATEGORICA[0])
ax.set_xlabel("Contribución media absoluta (SHAP, escala logit)"); ax.set_title("Importancia global"); plt.show()
imp.round(4)
""")
    md(f"""
**Lectura:** las variables que más pesan son {", ".join(nombres.get(v, v) for v in top.variable)}. Varias son de
control médico o pueden ser consecuencia de la diabetes: el modelo describe asociaciones, no causas.
""")
