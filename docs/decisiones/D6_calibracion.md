# D6 — Método de calibración: Platt sobre XGBoost

**Estado:** aceptada · **Fase:** M6

## Contexto
Los tres modelos salen casi calibrados sin corrección (pendiente 0,99–1,04, intercepto ≈ 0). Se compararon sin calibrar,
Platt, isotónica y Venn-Abers con validación cruzada anidada. Todos cumplen el requisito de admisión (D4).

## Decisión
Modelo elegido: **XGBoost con 10 variables** (mayor AP: 0,391) y calibración de Platt (empata con "sin calibrar" en
log-loss; se prefiere por su estabilidad con un modelo que se reentrenará).

## Hallazgo importante
Con ~365.000 personas, el intervalo de Venn-Abers es prácticamente un punto (ancho p95 = 0,0012). No expresa la
incertidumbre real del resultado. Ver D7.
