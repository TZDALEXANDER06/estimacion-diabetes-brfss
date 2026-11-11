# Modelado de diabetes declarada — BRFSS 2015

Repositorio del componente de aprendizaje automatico del proyecto de titulacion
*Sistema web basado en inteligencia artificial para la clasificacion probabilistica de diabetes
mediante indicadores de salud autodeclarados del BRFSS 2015* (PUCE, 2026).

Metodologia: CRISP-DM. Reporte del modelo: TRIPOD+AI. Plan detallado: `../PLAN_MODELADO.md`.

> El sistema **no realiza diagnostico medico**. La etiqueta es un diagnostico de diabetes *declarado*
> en una encuesta telefonica de EE. UU., no una prueba de laboratorio.

## Reproducir desde cero

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

1. Descargar `LLCP2015XPT.zip` desde https://www.cdc.gov/brfss/annual_data/annual_2015.html,
   descomprimirlo en `data/raw/` y guardar el codebook como `data/raw/codebook15_llcp.pdf`.
2. Ejecutar en orden:

| Fase | Comando | Resultado |
|---|---|---|
| M1 Cohorte | `python -m src.data.build_cohort` | `data/processed/cohorte.parquet` |
| M2 Particiones | `python -m src.data.split` | particiones selladas (`configs/particiones.sha256`) |
| M3 Línea base | `python -m src.experiments.m3_linea_base` | `reports/m3_*` |
| M4 Búsqueda (≈3 h) | `python -m src.experiments.m4_busqueda` | `reports/m4_mejores_parametros.json` (se reanuda si se interrumpe) |
| M4 Ablación | `python -m src.experiments.m4_ablacion` | `reports/m4_ablacion.csv` |
| M4 Importancia | `python -m src.experiments.m4_importancia` | permutación y SHAP |
| M5 Balanceo | `python -m src.experiments.m5_balanceo` | `reports/m5_balanceo.csv` |
| M6 Calibración | `python -m src.experiments.m6_calibracion` | `reports/m6_seleccion.json` |
| M6 Congelar | `python -m src.experiments.m6_congelar` | `artifacts/modelo_final.joblib` |
| Pruebas | `python -m pytest` | todas deben pasar |

Cuaderno que recorre todo el modelado: `notebooks/modelado_completo.ipynb` (los cuadernos por fase están en `notebooks/respaldo/`).

**Estado:** modelado terminado (M0–M6). Modelo congelado: XGBoost con 13 variables (decisiones D9 y D10) y calibración de Platt.
Evaluación final en el conjunto de prueba 2015 (ya ejecutada una vez; no se repite): `python -m src.validacion.prueba_2015`.
Validación externa con BRFSS 2025: `python -m src.validacion.externa_2025`.
Ajuste del intercepto para 2025 (decisión D11): `python -m src.validacion.recalibracion_2025`.
Reentrenamiento final con el 100 % de 2015 y ajuste para 2025 (decisión D12; artefacto `artifacts/modelo_final_100_2025.joblib`, el que usará la web): `python -m src.experiments.m7_reentrenar_100`.

## API (FastAPI)

| Comando | Resultado |
|---|---|
| `uvicorn api.main:app --reload` | Página web en `http://127.0.0.1:8000/` y API en el mismo servidor (documentación en `/docs`) |
| `python -m pytest tests/test_api.py` | Pruebas de la API |

- `GET /salud`: estado y modelo cargado.
- `GET /modelo`: ficha del modelo (variables, cortes, ajuste de 2025, población de referencia).
- `POST /prediccion`: recibe las 13 respuestas del formulario y devuelve el nivel, la probabilidad, el intervalo, la
  frecuencia natural, los factores (TreeSHAP) y el aviso de que no es un diagnóstico. No guarda las respuestas.
- Variables de entorno opcionales: `DIABETES_MODELO` (ruta de otro artefacto) y `DIABETES_ORIGENES` (orígenes CORS
  permitidos, separados por coma; por defecto `*`).
- Regla de nivel no concluyente: decisión D13.
- La página web vive en `../web/` (otra ruta con `DIABETES_WEB`). Si se abre desde otro servidor, la calculadora
  busca sola la API en `http://127.0.0.1:8000`; para un despliegue, se indica en `<meta name="ml-api">`.

## Reglas del proyecto

- **El conjunto de prueba se abre una sola vez**, con el modelo congelado, mediante
  `src.data.load.cargar_prueba(confirmo_apertura_unica=True, motivo=...)`, que deja registro en
  `reports/acceso_prueba.log`. Ya se abrió (14-10-2026); el script de evaluación se niega a correr de nuevo.
- Todo analisis exploratorio se hace **solo sobre el conjunto de desarrollo**.
- Los datos (`data/`) y los artefactos pesados no se suben a Git: se regeneran con los comandos anteriores.
- Las decisiones metodologicas se registran en `docs/decisiones/`.
