"""Fase 2 del cuaderno final: comprension de los datos con las 36 variables candidatas de la version final.

La usa construir_cuaderno_final.py. Las cifras de las lecturas se calculan al construir el cuaderno a partir de
data/processed/variables36.parquet (src.data.variables36) y de reports/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]

# Por que se selecciono cada variable (criterio de la seccion 2.2.4 de la tesis) y su relacion con el diagnostico
MOTIVO = {
    "edad": ("Principal factor de riesgo de la diabetes tipo 2: la prevalencia sube con cada década", "Anterior"),
    "sexo": ("Factor de riesgo clásico (incluido en el puntaje de la ADA y en el FINDRISC)", "Anterior"),
    "raza": ("La prevalencia de diabetes difiere entre grupos de origen y raza en Estados Unidos", "Anterior"),
    "educacion": ("Indicador socioeconómico asociado al acceso a la atención y al diagnóstico", "Socioeconómica"),
    "ingresos": ("Indicador socioeconómico asociado al acceso a la atención y al diagnóstico", "Socioeconómica"),
    "imc": ("La obesidad es uno de los factores de riesgo más fuertes de la diabetes tipo 2", "Anterior"),
    "hipertension": ("La hipertensión acompaña con frecuencia a la diabetes y es parte de los cuestionarios de riesgo",
                     "Anterior"),
    "med_presion": ("Indica hipertensión tratada y contacto frecuente con el sistema de salud", "Tratamiento"),
    "colesterol": ("La dislipidemia forma parte del síndrome metabólico asociado a la diabetes", "Anterior"),
    "control_colesterol": ("Refleja chequeos médicos, que es donde suele detectarse la diabetes", "Acceso a la atención"),
    "tabaquismo": ("El tabaquismo aumenta el riesgo de diabetes tipo 2", "Anterior"),
    "alcohol": ("Hábito asociado al riesgo metabólico; puede cambiar tras el diagnóstico", "Anterior (puede cambiar)"),
    "actividad": ("El sedentarismo es un factor de riesgo (incluido en el FINDRISC)", "Anterior"),
    "cardiopatia": ("La enfermedad coronaria comparte causas con la diabetes y es una de sus complicaciones",
                    "Bidireccional"),
    "salud_general": ("Resume el estado de salud percibido; empeora con enfermedades crónicas", "Posible consecuencia"),
    "dias_fisica": ("Carga de mala salud física en el último mes", "Posible consecuencia"),
    "dias_mental": ("Carga de mala salud mental en el último mes", "Posible consecuencia"),
    "dias_impedido": ("Días en que la salud impidió las actividades habituales", "Posible consecuencia"),
    "chequeo": ("Contacto reciente con el sistema de salud, donde se diagnostica la diabetes", "Acceso a la atención"),
    "medico_cabecera": ("Acceso a un médico habitual", "Acceso a la atención"),
    "empleo": ("Situación socioeconómica; incluye a quien no puede trabajar por salud", "Socioeconómica"),
    "acv": ("El accidente cerebrovascular comparte causas con la diabetes", "Bidireccional"),
    "artritis": ("Enfermedad crónica frecuente en personas con diabetes", "Comorbilidad"),
    "depresion": ("La depresión se asocia a la diabetes en ambas direcciones", "Comorbilidad"),
    "epoc": ("Enfermedad crónica que refleja carga de salud y tabaquismo", "Comorbilidad"),
    "asma": ("Enfermedad crónica asociada a obesidad e inflamación", "Comorbilidad"),
    "cancer": ("Enfermedad crónica; se usa como indicador de carga de salud", "Comorbilidad"),
    "renal": ("La enfermedad renal comparte causas con la diabetes y es una de sus complicaciones", "Bidireccional"),
    "ceguera": ("Los problemas graves de visión pueden ser una complicación de la diabetes", "Posible consecuencia"),
    "dificultad_caminar": ("Limitación física asociada a obesidad y a complicaciones de la diabetes",
                           "Posible consecuencia"),
    "limitacion": ("Limitación de actividades por problemas de salud", "Posible consecuencia"),
    "equipo_especial": ("Uso de bastón o silla de ruedas: limitación física", "Posible consecuencia"),
    "seguro": ("Acceso a la atención: sin seguro es menos probable el diagnóstico", "Acceso a la atención"),
    "barrera_costo": ("Barrera económica para ir al médico", "Acceso a la atención"),
    "vacuna_gripe": ("Contacto con servicios preventivos", "Acceso a la atención"),
    "vacuna_neumonia": ("Se recomienda especialmente a personas con enfermedades crónicas, como la diabetes",
                        "Acceso a la atención"),
}
FINAL = ["edad", "sexo", "raza", "imc", "hipertension", "med_presion", "colesterol", "control_colesterol",
         "salud_general", "renal", "vacuna_neumonia", "empleo", "dificultad_caminar", "cardiopatia", "alcohol"]


def _p(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", ",") + " %"


def _r(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def agregar(md, code) -> None:
    import sys
    sys.path.insert(0, str(RAIZ))
    from src.data.variables36 import DEFINICION

    df = pd.read_parquet(RAIZ / "data" / "processed" / "variables36.parquet")
    d = df[df.conjunto == "desarrollo"]
    y = d.diabetes_declarada
    falt = d[list(DEFINICION)].isna().mean().sort_values(ascending=False)
    pe = y.groupby(d.edad).mean()
    binarias = [v for v in DEFINICION if set(d[v].dropna().unique()) <= {0.0, 1.0}]
    razon = {v: y[d[v] == 1].mean() / y[d[v] == 0].mean() for v in binarias if v != "sexo"}
    orden = sorted(razon, key=razon.get, reverse=True)
    sg = y.groupby(d.salud_general).mean()

    md("""
---
# Fase 2 · Comprensión de los datos

**TRIPOD+AI:** fuente de datos, participantes, flujo de exclusiones y partición. **Decisiones:** D1, D2 y D14.

## 2.0 El archivo original del BRFSS 2015
El CDC publica la encuesta en un archivo SAS (`LLCP2015.XPT`, 1,1 GB) con **441.456 entrevistas y 330 variables**.
Así se ve tal como viene: cada fila es una persona encuestada y cada columna una pregunta o una variable calculada
por el CDC (las que empiezan con guion bajo). Los valores son **códigos**, no texto: por ejemplo, en `DIABETE3` el 1
significa "sí" y el 3 "no".
""")
    code("""
from src.config import ruta

lector = pd.read_sas(ruta("xpt"), format="xport", chunksize=5, encoding="latin-1")
original = next(lector)
print(f"Archivo original: 441.456 filas × {original.shape[1]} columnas")
pd.set_option("display.max_columns", 40)
original
""")
    code("""
# Las 330 columnas del archivo
print(", ".join(original.columns))
""")
    md(f"""
## 2.1 Las 36 variables que se usaron (42 preguntas)
De las 330 variables se tomaron **36** (que salen de **42 preguntas** del cuestionario: algunas variables combinan
dos preguntas, como el IMC, que usa estatura y peso). Son el punto de partida de la eliminación hacia atrás que llevó
al modelo final de 18 preguntas (decisión D14). Se recodificaron con `src/data/variables36.py`: los códigos "no
sabe", "se negó" y en blanco pasan a vacío, las respuestas sí/no a 1 y 0, y el IMC se divide entre 100.

Vista de las 36 variables ya recodificadas (primeras filas del conjunto de desarrollo):
""")
    code("""
from src.data.variables36 import DEFINICION

v36 = pd.read_parquet(RAIZ / "data" / "processed" / "variables36.parquet")
print(f"Personas elegibles: {len(v36):,} | variables: {len(DEFINICION)}")
v36[v36.conjunto == "desarrollo"].drop(columns=["conjunto", "peso"]).head(10)
""")
    md("""
## 2.2 Por qué se seleccionaron estas 36 variables
Se eligieron con **cuatro criterios**:
1. se preguntan a **todos** los participantes, en el núcleo de la encuesta;
2. una persona puede **responderlas sin exámenes** de laboratorio;
3. tienen una **asociación documentada** con la diabetes tipo 2 o con su atención;
4. **no** están dirigidas solo a personas que ya tienen diabetes (por eso se excluyen el uso de insulina, la edad al
   diagnóstico o el control de la glucosa, que darían la respuesta al modelo).

La última columna indica la relación de cada variable con el diagnóstico, porque en una encuesta todo se mide en el
mismo momento. **Final** marca las 15 variables (18 preguntas) que quedaron en el modelo publicado.
""")
    code("""
from seccion_datos36 import MOTIVO, FINAL

pd.set_option("display.max_rows", 60); pd.set_option("display.max_colwidth", 90)
pd.DataFrame([{"N.º": i + 1, "Variable": v, "Qué mide": DEFINICION[v][2], "Preguntas BRFSS": DEFINICION[v][0],
               "Variable del archivo": DEFINICION[v][1], "Por qué se seleccionó": MOTIVO[v][0],
               "Relación con el diagnóstico": MOTIVO[v][1], "Final": "Sí" if v in FINAL else ""}
              for i, v in enumerate(DEFINICION)]).set_index("N.º")
""")
    md("""
## 2.3 Flujo de exclusiones
Cuántas personas quedan en cada paso, partiendo de las 441.456 entrevistas.
""")
    code("""pd.read_csv(REP / "flujo_exclusiones.csv").rename(columns={"paso": "Paso", "personas": "Personas"})""")
    md("""
**Lectura:** se excluye a quien solo tuvo diabetes en el embarazo o no dio una respuesta válida. Quedan 429.360
personas para el modelo, de las cuales 57.256 (13,3 %) declararon diabetes; las 7.690 con prediabetes se guardan aparte.

## 2.4 Verificación contra el libro de códigos oficial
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
**Lectura:** la tabla muestra la pregunta de diabetes como ejemplo. Las frecuencias del archivo coinciden exactamente
con el documento oficial: el archivo se leyó y se codificó bien.

## 2.5 Prevalencia cruda y ponderada
La encuesta no es proporcional a la población: tiene más personas mayores de las que le corresponderían. Los pesos
muestrales lo corrigen. La diferencia importa para saber a qué población se refiere la probabilidad (decisión D8).
""")
    code("""
pd.read_csv(REP / "prevalencias.csv").rename(columns={"poblacion": "Población", "prevalencia_cruda": "Cruda",
                                                      "prevalencia_ponderada": "Ponderada"}).round(4)
""")
    md("""
## 2.6 Particiones selladas
Desarrollo (85 %) y prueba (15 %), estratificadas para que ambas tengan la misma prevalencia. La partición se guardó
con una huella SHA-256: si alguien la cambiara, las pruebas automáticas fallarían.
""")
    code("""
pd.read_csv(REP / "particiones_resumen.csv").rename(columns={"conjunto": "Conjunto", "personas": "Personas",
                                                             "positivos": "Con diabetes", "prevalencia": "Prevalencia"})
""")
    md("""
## 2.7 Exploración de las 36 variables (solo con el conjunto de desarrollo)
La exploración usa únicamente desarrollo, para que nada de lo que se vea influya en la evaluación final.

### 2.7.1 Datos faltantes por variable
""")
    code("""
from src.data.load import cargar_desarrollo   # se usa más adelante en el cuaderno

dv = v36[v36.conjunto == "desarrollo"]
y36 = dv.diabetes_declarada
falt36 = (dv[list(DEFINICION)].isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 9))
viz.barras_con_error(ax, falt36.index, falt36.values, np.zeros(len(falt36)), viz.CATEGORICA[0], formato="{:.1f} %")
ax.set_title("Porcentaje de datos faltantes por variable (desarrollo)"); ax.set_xlabel("% de personas sin dato")
plt.show()
""")
    md(f"""
**Lectura:** las variables con más faltantes son {falt.index[0]} ({_p(falt.iloc[0])}), {falt.index[1]}
({_p(falt.iloc[1])}) y {falt.index[2]} ({_p(falt.iloc[2])}). En `colesterol` el vacío incluye a quienes **nunca se
midieron el colesterol**, que es información y no ruido. Por eso no se eliminan personas: los faltantes se tratan
dentro de cada modelo (decisión D2).

### 2.7.2 Diabetes declarada según edad e índice de masa corporal
""")
    code("""
edades = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
pe = y36.groupby(dv["edad"]).mean()
pi = y36.groupby(pd.cut(dv["imc"], [0, 18.5, 25, 30, 35, 40, 100],
                        labels=["<18,5", "18,5-25", "25-30", "30-35", "35-40", "40+"], right=False), observed=True).mean()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
a1.plot(range(len(pe)), pe.values * 100, marker="o", markersize=6, color=viz.CATEGORICA[0])
a1.set_xticks(range(len(pe)), edades[:len(pe)], rotation=45)
a1.set_title("Por grupo de edad"); a1.set_ylabel("% con diabetes declarada")
viz.barras_con_error(a2, list(pi.index), pi.values * 100, np.zeros(len(pi)), viz.CATEGORICA[0], formato="{:.1f} %")
a2.set_title("Por índice de masa corporal"); a2.set_xlabel("% con diabetes declarada")
plt.tight_layout(); plt.show()
""")
    md(f"""
**Lectura:** la diabetes declarada sube con la edad (de {_p(pe.iloc[0])} entre 18 y 24 años a {_p(pe.max())} en el
grupo de mayor prevalencia) y con el IMC.

### 2.7.3 Diabetes declarada en las variables de sí o no
Para cada variable se compara la proporción con diabetes declarada entre quienes responden "sí" y quienes responden
"no". La razón indica cuántas veces más diabetes hay en el grupo "sí".
""")
    code("""
bin36 = [v for v in DEFINICION if set(dv[v].dropna().unique()) <= {0.0, 1.0} and v != "sexo"]
t = pd.DataFrame([{"Variable": v, "Qué mide": DEFINICION[v][2],
                   "% con diabetes si responde sí": 100 * y36[dv[v] == 1].mean(),
                   "% con diabetes si responde no": 100 * y36[dv[v] == 0].mean()} for v in bin36])
t["Razón sí / no"] = t.iloc[:, 2] / t.iloc[:, 3]
t = t.sort_values("Razón sí / no", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 8))
yy = np.arange(len(t))
ax.barh(yy - 0.2, t.iloc[:, 2], height=0.38, color=viz.CATEGORICA[0], label="Responde sí")
ax.barh(yy + 0.2, t.iloc[:, 3], height=0.38, color=viz.CATEGORICA[1], label="Responde no")
ax.set_yticks(yy, t.Variable); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("% con diabetes declarada"); ax.set_title("Diabetes declarada según cada variable de sí o no"); ax.legend()
plt.show()
t.round(2)
""")
    md(f"""
**Lectura:** las variables con mayor diferencia son {orden[0]} (razón {_r(razon[orden[0]])}), {orden[1]}
({_r(razon[orden[1]])}) y {orden[2]} ({_r(razon[orden[2]])}). Muchas de las que más separan son de **tratamiento,
control médico o posibles consecuencias** de la enfermedad, no factores de riesgo previos: por eso el modelo final
reconoce mejor a quien ya fue atendido. El **consumo elevado de alcohol** aparece asociado a *menos* diabetes
(razón {_r(razon['alcohol'], 2)}); en una encuesta transversal eso no significa que proteja: es probable que quienes
reciben el diagnóstico reduzcan el consumo. Por eso la aplicación nunca lo muestra como factor protector.

### 2.7.4 Diabetes declarada según la salud general percibida
""")
    code("""
nombres_sg = {1: "Excelente", 2: "Muy buena", 3: "Buena", 4: "Regular", 5: "Mala"}
sg = y36.groupby(dv["salud_general"]).mean().rename(index=nombres_sg) * 100
fig, ax = plt.subplots(figsize=(7, 3.5))
viz.barras_con_error(ax, list(sg.index), sg.values, np.zeros(len(sg)), viz.CATEGORICA[0], formato="{:.1f} %")
ax.set_xlabel("% con diabetes declarada"); ax.set_title("Por salud general percibida"); plt.show()
""")
    md(f"""
**Lectura:** la proporción con diabetes declarada pasa de {_p(sg.iloc[0])} entre quienes dicen tener salud excelente
a {_p(sg.iloc[-1])} entre quienes la consideran mala. Es la variable con más peso en el modelo final, pero puede
empeorar **porque** la persona ya tiene diabetes: describe una asociación, no una causa.
""")
