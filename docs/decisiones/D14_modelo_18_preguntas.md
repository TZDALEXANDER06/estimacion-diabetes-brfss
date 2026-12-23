# D14 — Versión final: modelo de 18 preguntas

**Estado:** aceptada · **Fase:** modelado, evaluación y despliegue · **Modifica:** D9 y D10 (variables del modelo
publicado)

## Contexto
El modelo de 13 preguntas (D9 y D10) solo usa factores de riesgo previos al diagnóstico y alcanza una AP de 0,408 en
validación cruzada. Para comprobar cuánto se puede mejorar con preguntas que una persona igual puede responder sin
exámenes, se amplió el conjunto candidato a 42 preguntas (36 variables) del núcleo del BRFSS 2015, incluidas preguntas
de tratamiento y de control médico, y se hizo una eliminación hacia atrás por importancia con validación cruzada
**solo en el conjunto de desarrollo** (364.956 personas). El registro está en `reports/m8_busqueda_trayectoria.json`.

## Decisión
Se publica un modelo XGBoost con **18 preguntas (15 variables)**: edad, sexo, origen y raza, IMC (estatura y peso),
presión alta, medicamento para la presión, colesterol alto, última medición del colesterol, salud general, enfermedad
renal, vacuna contra la neumonía, situación laboral, dificultad para caminar, infarto o enfermedad coronaria y tragos
de alcohol por semana. Se excluyen los ingresos por la misma razón de D10 (tramos en dólares nominales).
Hiperparámetros: 8 configuraciones con parada temprana y validación cruzada de 3 partes (`PARAMS` en
`src/experiments/m8_modelo_18.py`). Se mantiene el resto del protocolo: Platt, Venn-Abers, cortes de D7, regla D13,
ajuste del intercepto de D11 y reentrenamiento con el 100 % de D12.

## Corrección posterior (diciembre de 2026)
El formato SAS guarda el 0 como 5,4e-79. La variable de alcohol se discretizaba con un tramo cerrado en 0, así que las
208.460 personas que no beben quedaban en el tramo "1 a 7 tragos". Se corrigió en `src/models/preguntas18.py`, se
reentrenó (m8) y se repitieron todos los análisis (m9). Los artefactos anteriores quedan en
`artifacts/respaldo_antes_correccion_alcohol/`. La prueba `test_cero_tragos_del_formato_sas_es_ninguno` evita que se
repita.

## Consecuencias
- La AP sube de 0,408 a cerca de 0,478 (validación cruzada), pero la mejora viene sobre todo de preguntas de
  tratamiento y control médico: el modelo reconoce mejor a quien **ya es paciente** que a quien tiene riesgo sin
  diagnóstico. Se declara como limitación.
- La evaluación completa (comparación de algoritmos, calibración anidada, balanceo, prueba sellada abierta una vez
  para este modelo, prediabetes, equidad y SHAP) está en `src/experiments/m9_evaluacion_18.py` y `reports/m9_*`.
- La web usa `artifacts/modelo_18_preguntas_2025.joblib` en las rutas `/v2/modelo` y `/v2/prediccion`.
