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
| Pruebas | `python -m pytest` | todas deben pasar |

Las fases M3 a M6 se documentan a medida que se completan (ver `notebooks/`).

## Reglas del proyecto

- **El conjunto de prueba esta sellado.** Solo se abre una vez, con el modelo congelado, mediante
  `src.data.load.cargar_prueba(confirmo_apertura_unica=True, motivo=...)`, que deja registro.
- Todo analisis exploratorio se hace **solo sobre el conjunto de desarrollo**.
- Los datos (`data/`) y los artefactos pesados no se suben a Git: se regeneran con los comandos anteriores.
- Las decisiones metodologicas se registran en `docs/decisiones/`.
