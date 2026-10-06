# D4 — Métrica principal AP, con la calibración como requisito de admisión

**Estado:** aceptada · **Fase:** M3–M6

## Contexto
La exactitud global es engañosa (un modelo trivial acierta ~87 %) y el macro F1 depende de un umbral arbitrario.
Como la aplicación muestra probabilidades, estas deben coincidir con lo que realmente ocurre.

## Decisión
1. **Requisito de admisión:** pendiente de calibración entre 0,90 y 1,10 e |intercepto| ≤ 0,10.
2. **Selección:** mayor Average Precision (AP) entre los modelos admitidos.
3. **Decisión:** los umbrales se eligen con el beneficio neto (curva de decisión).
Se reportan además AUROC, Brier, Brier Skill Score y log-loss.

## Consecuencias
Un modelo que discrimine muy bien pero dé probabilidades distorsionadas queda descartado.
