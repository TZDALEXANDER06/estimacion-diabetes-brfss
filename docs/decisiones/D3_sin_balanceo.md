# D3 — Sin balanceo de clases en el modelo final

**Estado:** aceptada (se contrasta en M5) · **Fase:** M3–M5

## Contexto
La prevalencia es 13,3 % (≈ 48.700 positivos en desarrollo): no hay escasez de casos. La aplicación mostrará
probabilidades, y las correcciones de desbalance desplazan esas probabilidades hacia arriba
(Van den Goorbergh et al., 2022; Carriero et al., 2025).

## Decisión
El modelo final se entrena con la distribución natural y minimizando log-loss. El desbalance se maneja al elegir
los umbrales de decisión. El efecto del balanceo se mide en un experimento aparte (M5, hipótesis H3).

## Consecuencias
Las probabilidades conservan su significado. imbalanced-learn solo se usa en el experimento.
