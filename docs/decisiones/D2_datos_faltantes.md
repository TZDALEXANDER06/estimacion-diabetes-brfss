# D2 — Datos faltantes: recodificar a NaN y no eliminar filas

**Estado:** aceptada · **Fase:** M1

## Contexto
Exigir respuestas completas en las 21 variables dejaría 251.610 de 437.050 personas (57,6 %), y la pérdida
no es aleatoria: se conserva el 61,7 % de quienes tienen diabetes frente al 56,9 % de quienes no.
Además, parte del faltante tiene significado: en `_RFCHOL`, 59.154 personas aparecen en blanco porque nunca
se midieron el colesterol.

## Decisión
"No sabe", "rechaza" y "no aplica" pasan a NaN y no se elimina ninguna fila.
- Regresión logística: imputación por mediana **con indicador de faltante**, dentro del pipeline.
- Random Forest y XGBoost: manejo nativo de NaN.

## Consecuencias
Se evita el sesgo de selección y se conserva la información del faltante. Una prueba automática verifica que
la imputación aprende solo del fold de entrenamiento.
