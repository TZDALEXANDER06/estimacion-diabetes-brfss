# D9 — El modelo publicado usa 12 variables

**Estado:** aceptada (decisión del autor) · **Fase:** M6 · **Reemplaza en este punto a** la selección de 10 variables de D6–D7.

## Decisión
Modelo publicado: las 10 variables anteriores al diagnóstico (M-risk) **más** accidente cerebrovascular (`acv`) e
infarto o cardiopatía (`cardiopatia`). XGBoost con los hiperparámetros de M-risk (D5) y calibración de Platt.

## Evidencia (validación cruzada anidada, desarrollo)
| Modelo | AP | AUROC | Pendiente | Intercepto |
|---|---|---|---|---|
| 10 variables | 0,391 | 0,814 | 1,005 | 0,000 |
| **12 variables** | **0,404** | **0,819** | 1,006 | 0,000 |
| 13 variables (+ control de colesterol) | 0,404 | 0,820 | — | — |

Cortes: bajo 0,076 (sensibilidad 90 %, especificidad 55 %); alto 0,290 (especificidad 90 %, sensibilidad 45 %).

| Nivel | Personas | Con diabetes declarada |
|---|---|---|
| Bajo | 49,0 % | 2,7 % |
| No concluyente | 36,3 % | 16,4 % |
| Elevado | 14,7 % | 41,1 % |

## Alternativas
- 10 variables: más limpio conceptualmente; respaldado en `artifacts/respaldo_10vars/` y `reports/m6_10vars/`.
- 13 variables: el control de colesterol mide acceso al médico y no suma (+0,001 AP); descartado.

## Consecuencias y limitación
La relación de ACV e infarto con la diabetes es bidireccional: son factores de riesgo y también complicaciones.
Parte de la mejora puede provenir de reconocer a personas ya diagnosticadas; se declara como limitación.
El formulario tiene 2 preguntas más. La media ponderada de las probabilidades (10,0 %) sigue cerca de la
prevalencia ponderada (10,7 %): D8 se mantiene.
