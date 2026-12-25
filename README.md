# Estimación de la probabilidad de diabetes declarada (BRFSS)

Modelo de aprendizaje automático **calibrado y explicable** y su despliegue en un **sistema web**, a partir de la
encuesta BRFSS de los CDC de Estados Unidos. Proyecto de titulación de Ingeniería en Sistemas, Pontificia Universidad
Católica del Ecuador (2026).

**Aplicación publicada:** https://estimacion-diabetes-brfss.vercel.app · **API:** https://estimacion-diabetes-brfss.vercel.app/docs

> El sistema **no realiza diagnóstico médico**. Estima qué tan parecido es un perfil al de personas que **declararon**
> un diagnóstico de diabetes en una encuesta telefónica de EE. UU.; no reemplaza una prueba de glucosa o HbA1c.

## Qué hace

Con **18 preguntas** que cualquier persona puede responder sin exámenes (edad, IMC, presión, colesterol, salud
general, entre otras), la aplicación devuelve:

- una **probabilidad calibrada** y su margen de error (Venn-Abers);
- un **nivel** (bajo, medio o alto) con dos cortes derivados de los datos (sensibilidad y especificidad de 90 %);
- los **factores** que más subieron o bajaron la estimación (TreeSHAP), y un aviso de que no es un diagnóstico.

## Resultados

| Evaluación | Personas | AP | AUROC | Pendiente de calibración |
|---|---|---|---|---|
| Validación cruzada (5 partes), BRFSS 2015 | 429.360 | 0,478 | 0,858 | 1,00 \* |
| Conjunto de prueba sellado (abierto una vez) | 64.404 | 0,473 | 0,857 | 1,00 |
| Validación externa, BRFSS 2025 | 342.539 | 0,462 | 0,836 | 0,95 |

\* Tras calibrar con Platt sobre esas mismas predicciones, vale 1 por construcción; la evidencia independiente es la de
la prueba sellada y la de 2025.

La prevalencia es 13,3 % en 2015 (AP de un modelo al azar: 0,133). En 2025 la diabetes declarada sube a 15,1 % y el
nivel de las probabilidades se actualiza con un ajuste del intercepto evaluado en datos independientes.

## Cómo se hizo

- **Datos:** archivo original `LLCP2015.XPT` del CDC (441.456 entrevistas, 330 variables), verificado contra el libro
  de códigos; validación externa con BRFSS 2025.
- **Metodología:** CRISP-DM para el proceso y TRIPOD+AI para el reporte; cada decisión está en `docs/decisiones/`.
- **Selección de preguntas:** eliminación hacia atrás desde 42 preguntas (36 variables) hasta 18 (15 variables).
- **Modelos comparados:** regresión logística, Random Forest y XGBoost (elegido), con validación cruzada anidada para
  la calibración (Platt) y sin balanceo de clases (se comprobó que solo distorsiona las probabilidades).
- **Evaluación:** conjunto de prueba sellado, grupo de prediabetes, curva de decisión y equidad por subgrupos.

## Tecnologías

Python 3.12 · pandas · scikit-learn · XGBoost · venn-abers · SHAP · FastAPI · Pydantic · pytest ·
HTML, CSS y JavaScript sin frameworks · Vercel.

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/` | Construcción de la cohorte, particiones, experimentos (M3–M9), evaluación y validación |
| `api/` | API REST con FastAPI (rutas `/v2/*` para el modelo de 18 preguntas) |
| `web/` | Página web y calculadora |
| `notebooks/` | Cuaderno que recorre todo el modelado en orden CRISP-DM (`modelado_completo - Final completo.ipynb`) |
| `reports/` | Resultados de cada fase (tablas y JSON) |
| `tests/` | 70 pruebas automatizadas |
| `docs/decisiones/` | Registro de decisiones D1 a D14 |
| `configs/` | Reglas de recodificación y configuración |

## Usarlo en tu computadora

El modelo final ya viene incluido (`artifacts/modelo_18_preguntas_2025.joblib`, 35 MB): no hace falta descargar los
datos ni entrenar. Se necesita Python 3.12.

```bash
git clone https://github.com/TZDALEXANDER06/estimacion-diabetes-brfss.git
cd estimacion-diabetes-brfss
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn api.main:app
```

En Linux o macOS: `python3.12 -m venv .venv` y `.venv/bin/python` en lugar de `.venv/Scripts/python`.

- Página web: `http://127.0.0.1:8000/`
- Documentación interactiva de la API: `http://127.0.0.1:8000/docs`

Ejemplo de consulta a la API:

```python
import httpx

persona = {"edad": 55, "sexo": "mujer", "hispano": "si", "raza": "mestiza", "estatura_cm": 160, "peso_kg": 80,
           "presion_alta": "si", "medicamento_presion": "si", "colesterol_alto": "no",
           "ultima_medicion_colesterol": "menos_1", "infarto": "no", "enfermedad_coronaria": "no",
           "enfermedad_renal": "no", "salud_general": "buena", "dificultad_caminar": "no", "vacuna_neumonia": "no",
           "situacion_laboral": "empleado", "tragos_semana": "ninguno"}
r = httpx.post("http://127.0.0.1:8000/v2/prediccion", json=persona).json()
print(r["titulo"], r["porcentaje"], "%")
```

> El archivo `.joblib` se abre con `pickle`: cárgalo solo si lo descargaste de este repositorio.

## Reproducir el entrenamiento

Los datos del BRFSS (2,2 GB) y los demás modelos no se suben al repositorio. Para regenerarlos:

1. Descargar los archivos de 2015 y 2025 en formato SAS (XPT) desde https://www.cdc.gov/brfss/annual_data/annual_data.htm
   y descomprimirlos en `data/raw/` como `LLCP2015.XPT` y `LLCP2025.XPT`.
2. Ejecutar en orden:

| Paso | Comando |
|---|---|
| Cohorte y particiones selladas | `python -m src.data.build_cohort` y `python -m src.data.split` |
| Primera versión (13 preguntas) | `python -m src.experiments.m3_linea_base` … `m7_reentrenar_100` |
| Modelo final de 18 preguntas | `python -m src.experiments.m8_modelo_18` |
| Evaluación completa del modelo final | `python -m src.experiments.m9_evaluacion_18` |
| Variables del cuaderno | `python -m src.data.variables36` |
| Pruebas | `python -m pytest` (las que necesitan los datos se omiten si no están) |

## Reglas del proyecto

- El conjunto de prueba (15 %) está sellado con una huella SHA-256 y solo se abre con una confirmación que queda
  registrada en `reports/acceso_prueba.log`; se abrió una vez para cada versión del modelo, ya congelada.
- Toda la exploración y las decisiones se hacen solo con el conjunto de desarrollo.

## Autor

Anthony Alexander Orozco Jimenez · Director: Milton Giovanny Moncayo Unda · PUCE, 2026.
