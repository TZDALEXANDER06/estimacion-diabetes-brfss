# D1 — Problema binario con la prediabetes apartada

**Estado:** aceptada · **Fase:** M1

## Contexto
`DIABETE3` tiene tres respuestas útiles: diabetes (1), no (3) y prediabetes o diabetes limítrofe (4).
La prediabetes solo se registra cuando la persona la menciona espontáneamente (1,74 % de las entrevistas),
mientras que el CDC estima que el 33,9 % de los adultos la tiene y solo el 11,6 % lo sabe
(National Diabetes Statistics Report, 2017). En una exploración preliminar, un modelo de tres clases la predijo
1 vez en 37.742 casos de prueba.

## Decisión
Objetivo binario `diabetes_declarada`: 1 = código 1, 0 = código 3. Las 7.690 personas con código 4 no se usan
para entrenar ni para la prueba; se reservan como grupo de validación. Se excluyen los códigos 2, 7, 9 y blanco.

## Alternativas consideradas
- Tres clases: descartada (la clase prediabetes no es aprendible con esta etiqueta).
- Prediabetes como negativa o como positiva: se reportan como análisis de sensibilidad. En la exploración
  preliminar las tres opciones dieron el mismo AUROC (0,797), así que la decisión es de significado, no de rendimiento.

## Consecuencias
La probabilidad significa "diagnóstico de diabetes declarado". El grupo de prediabetes permite comprobar si la
puntuación se comporta como un gradiente (hipótesis H4).
