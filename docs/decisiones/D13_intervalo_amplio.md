# D13 — Criterio absoluto para un intervalo de Venn-Abers "amplio"

**Estado:** aceptada · **Fase:** despliegue (API) · **Modifica:** la regla de nivel no concluyente (D7)

## Contexto
El plan establece que el resultado se muestra como **no concluyente** cuando el intervalo de Venn-Abers es amplio o
cruza un corte. En M6 "amplio" se definió como "más ancho que el percentil 95 de todos los intervalos" (0,0013).
Al probar la API se detectó que esa regla relativa marca como no concluyente a personas de riesgo alto: con 73 % de
probabilidad, un perfil quedaba "no concluyente". En las predicciones fuera de muestra del desarrollo:

| Probabilidad | Ancho mediano del intervalo | Marcados por la regla del percentil 95 |
|---|---|---|
| < 0,075 | 0,0002 | 2,9 % |
| 0,29 – 0,40 | 0,0004 | 7,1 % |
| > 0,50 | 0,0009 | **36,3 %** |

Los intervalos miden 0,1–0,2 puntos porcentuales: no son amplios en ningún sentido práctico. La regla cambiaba de nivel
al 3,4 % de las personas, sobre todo a las de mayor riesgo, lo contrario de su intención.

## Decisión
Un intervalo es **amplio si mide más de 5 puntos porcentuales** (0,05), umbral que solo supera el 0,006 % de las
personas. La regla de "el intervalo cruza un corte" no cambia. Se aplica en `src/experiments/m7_reentrenar_100.py`
(constante `ANCHO_AMPLIO`) y, por tanto, en el modelo de la web (`modelo_final_100_2025.joblib`).

## Consecuencias
- Las métricas de los cortes (sensibilidad, especificidad, precisión, F1) y las de discriminación y calibración **no
  cambian**: se calculan con los cortes, no con esta regla.
- Cambia la distribución de niveles. En la prueba 2015 (recalculado con las predicciones guardadas, sin reabrir la
  prueba): bajo 48,6 % → **49,2 %**; no concluyente 37,4 % → **35,9 %**; elevado 13,9 % → **14,9 %** (41,3 % con
  diabetes declarada). Las tablas de niveles del notebook (Fases 5a y 5c) y de `reports/prueba_2015_niveles` y
  `reports/r2025_niveles` se calcularon con la regla anterior y deben leerse con esta nota.
- Los artefactos de 85 % (`modelo_final.joblib`, `modelo_final_2025.joblib`) conservan la regla anterior como
  evidencia de lo que se evaluó; no los usa la web.
