# D5 — Hiperparámetros ajustados en M-risk y M-full

**Estado:** aceptada · **Fase:** M4

## Decisión
La búsqueda aleatoria (5 folds, optimiza log-loss) se hizo sobre M-risk (el modelo que se publica) y M-full
(el techo de referencia). Los mejores parámetros de M-risk se reutilizan en M-core y los de M-full en M-clin y en
M-full sin consecuencias.

## Motivo
Buscar en los cuatro grupos multiplicaba por dos el tiempo de cómputo (unas 3 horas ya sin eso) con poca ganancia
esperada, porque los grupos son anidados y similares.

## Consecuencia
Las comparaciones entre grupos usan hiperparámetros ligeramente más favorables para M-risk y M-full. Se declara como limitación.
Resultados (AP): regresión logística 0,361 / 0,414; Random Forest 0,388 / 0,442; XGBoost 0,391 / 0,447 (10 / 21 variables).
