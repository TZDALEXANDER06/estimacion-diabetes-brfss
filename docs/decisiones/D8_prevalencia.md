# D8 — Anclaje de la prevalencia

**Estado:** aceptada · **Fase:** M6

## Contexto
Prevalencia en desarrollo: 13,3 % sin ponderar y 10,7 % ponderada. Entrenado sin pesos, el modelo podría estimar de más.

## Resultado
La media ponderada de las probabilidades del modelo (10,0 %) es cercana a la prevalencia ponderada (10,7 %).

## Decisión
No se recalibra el intercepto: la diferencia es de 0,7 puntos. La interfaz indicará que la población de referencia es
adultos de EE. UU. (BRFSS 2015). En la validación con BRFSS 2025 se vuelve a medir.
