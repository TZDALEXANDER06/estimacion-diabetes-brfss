# D11 — Ajuste del intercepto para 2025: la web usa probabilidades actualizadas

**Estado:** aceptada (decisión del autor) · **Fase:** validación externa y despliegue · **Modifica:** D7 (cortes) para la versión web

## Contexto
En el conjunto de prueba de 2015 el modelo está bien calibrado (intercepto −0,003). En BRFSS 2025 **subestima** de forma
general (intercepto +0,16): la diabetes declarada es más frecuente que en 2015. El orden de riesgo se mantiene (AUROC 0,803),
así que el problema es solo el nivel general de las probabilidades, no el modelo.

## Decisión
Actualizar el modelo con una **recalibración global** (ajuste del intercepto), sin reentrenar:
`p_2025 = sigmoide(logit(p) + δ)`.
- La cohorte 2025 (342 539 personas) se divide en dos mitades estratificadas (semilla 42).
  Con la mitad **A** se estiman δ y los cortes; con la mitad **B** se evalúa.
- δ = **0,159** (IC 95 %: 0,145–0,175), es decir, las *odds* se multiplican por 1,17.
- Los cortes se rederivan en A con el **mismo criterio de D7** (sensibilidad ≥ 90 %, especificidad ≥ 90 %): **0,081 y 0,325**.
- Se prefirió una corrección de un solo parámetro porque la pendiente (0,93) está dentro del rango aceptado; corregir también la
  pendiente o reentrenar agregaría riesgo de sobreajuste sin un problema que lo justifique.

## Resultados en la mitad B (no usada para el ajuste)
| | Original | Ajustado, cortes 2015 | **Ajustado, cortes 2025** |
|---|---|---|---|
| Intercepto de calibración | +0,164 | +0,004 | **+0,004** |
| Probabilidad media ponderada (prevalencia ponderada 12,8 %) | 11,2 % | 12,6 % | **12,6 %** |
| AP / AUROC | 0,399 / 0,803 | igual | igual |
| Sensibilidad en el corte bajo | 0,889 | 0,908 | **0,899** |
| Especificidad en el corte alto | 0,901 | 0,873 | **0,901** |

Mantener los cortes de 2015 con las probabilidades ajustadas bajaría la especificidad del nivel elevado a 0,873 (incumple D7);
por eso se rederivan.

## Consecuencias
- El modelo congelado (`artifacts/modelo_final.joblib`) **no cambia**: sigue siendo la evidencia de la evaluación en 2015.
- La versión para la web es `artifacts/modelo_final_2025.joblib` (mismo modelo y calibrador, más δ y los cortes 2025).
- El ajuste corrige el nivel general y deja parejos sexo, edad y educación (|intercepto| ≤ 0,08), pero **no** corrige el
  gradiente por ingresos (+0,31 en el tramo más bajo, −0,35 en el más alto): se mantiene como limitación declarada.
- Si en el futuro se publica una encuesta BRFSS más reciente, el mismo script (`python -m src.validacion.recalibracion_2025`)
  sirve de procedimiento para repetir la actualización.
