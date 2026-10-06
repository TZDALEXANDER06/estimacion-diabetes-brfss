# D10 — Se agrega el nivel educativo: el modelo publicado usa 13 variables

**Estado:** aceptada (decisión del autor) · **Fase:** M6 y validación externa · **Modifica:** D9 (12 variables)

## Contexto
La validación con BRFSS 2025 mostró que el modelo de 12 variables subestimaba la probabilidad en las personas de menor
escolaridad e ingresos. El patrón ya existía en el desarrollo 2015 (intercepto +0,40 sin bachillerato; −0,20 universitarios),
así que es estructural. El análisis de sensibilidad probó 13 (+ educación) y 14 (+ educación + ingresos) variables.

## Decisión
Agregar `educacion` (`_EDUCAG`, 4 niveles). Los ingresos quedan fuera: sus tramos en dólares nominales no son comparables
en el tiempo (inflación) ni trasladables a Ecuador, y en 2025 empeoraban la calibración general.

## Resultados (XGBoost + Platt)
| | 12 variables | **13 variables** |
|---|---|---|
| AP desarrollo / 2025 | 0,404 / 0,395 | **0,409 / 0,399** |
| AUROC desarrollo / 2025 | 0,819 / 0,800 | **0,822 / 0,803** |
| Intercepto por educación, 2025 (rango) | −0,06 a +0,59 | **+0,14 a +0,19** |
| Intercepto por ingresos, 2025 (tramo más bajo) | +0,53 | +0,46 |
| Cortes | 0,076 / 0,290 | 0,075 / 0,291 |

## Consecuencias
- Desaparece el sesgo por nivel educativo; el de ingresos se reduce solo en parte y se declara como limitación.
- Una pregunta más en el formulario (nivel educativo), no sensible.
- El modelo de 12 variables queda respaldado en `artifacts/respaldo_12vars/` y `reports/m6_12vars/`.
