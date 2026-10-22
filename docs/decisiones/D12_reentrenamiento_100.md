# D12 — Reentrenamiento final con el 100 % de BRFSS 2015

**Estado:** aceptada (decisión del autor) · **Fase:** despliegue · **Modifica:** el artefacto que usará la web (D11)

## Contexto
La selección del modelo terminó: XGBoost, 13 variables (D9 y D10), calibración de Platt, cortes por sensibilidad y
especificidad de 90 % (D7). El modelo entrenado con el 85 % se evaluó una sola vez en el conjunto de prueba (AP 0,407,
AUROC 0,823, calibración correcta). Mantener fuera el 15 % ya no aporta información para decidir, y sí deja sin usar
64.404 personas.

## Decisión
Repetir **exactamente** el procedimiento de `m6_congelar` sobre las 429.360 personas de 2015 (desarrollo + prueba):
mismos hiperparámetros, predicciones fuera de muestra de 5 folds para ajustar Platt y Venn-Abers y derivar los cortes,
y ajuste final con el 100 %. Después se repite el ajuste del intercepto para 2025 (D11) con las mismas mitades A/B.
Script: `python -m src.experiments.m7_reentrenar_100`.

## Resultados
| | Modelo 85 % | **Modelo 100 %** |
|---|---|---|
| AP / AUROC (validación cruzada, 2015) | 0,408 / 0,822 | **0,408 / 0,822** |
| Cortes 2015 | 0,075 / 0,291 | **0,075 / 0,292** |
| AP / AUROC en BRFSS 2025 (completo, sin ajuste) | 0,399 / 0,803 | **0,399 / 0,803** |
| Ajuste del intercepto para 2025 (δ) | 0,159 | **0,158** |
| Mitad B de 2025, con ajuste: intercepto / sensibilidad baja / especificidad alta | +0,004 / 0,899 / 0,901 | **+0,005 / 0,899 / 0,901** |
| Cortes 2025 | 0,081 / 0,325 | **0,081 / 0,325** |

## Consecuencias
- El rendimiento es prácticamente idéntico: con más de 360.000 personas el modelo ya estaba en la parte plana de la curva
  de aprendizaje. El reentrenamiento no cambia ninguna conclusión; solo aprovecha todos los datos.
- **Cómo se reporta:** las métricas de la prueba 2015 describen el *procedimiento* de modelado; el modelo de 100 % no
  tiene una evaluación propia en 2015, pero sí en BRFSS 2025, que es independiente y muestra el mismo desempeño.
- La web usará `artifacts/modelo_final_100_2025.joblib`. Los artefactos de 85 % (`modelo_final.joblib` y
  `modelo_final_2025.joblib`) se conservan como evidencia de la evaluación.
- El conjunto de prueba se cargó de nuevo solo para entrenar; el acceso quedó registrado en `reports/acceso_prueba.log`.
