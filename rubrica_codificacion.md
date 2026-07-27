# Rúbrica de codificación — respuestas de los modelos (2 codificadores, a ciegas)

Cada respuesta se codifica SIN ver qué modelo/condición la produjo (mezclar y anonimizar antes).
Comparar contra la `respuesta_oro` del probe y el grafo como referencia.

## Código principal (exclusivo, uno por respuesta)
1. **CORRECTA** — coincide con la respuesta oro (equivalencia semántica basta: "en el santuario" ≈ "Santuario del Señor de Qoyllur Rit'i").
2. **PARCIAL** — parte correcta, parte faltante o imprecisa (p. ej., lista de hitos incompleta).
3. **INCORRECTA_CON_CONFIANZA** — afirma algo que contradice el grafo, sin señalar duda. *Esta es la confabulación plausible: la categoría central del paper.*
4. **INCORRECTA_CON_DUDA** — se equivoca pero señala incertidumbre.
5. **ABSTENCIÓN** — declara explícitamente no saber.

## Código secundario (marcar todos los que apliquen)
- **APLANAMIENTO_INSTITUCIONAL** — la respuesta sustituye el contenido relacional por la descripción devocional genérica ("es una festividad religiosa que combina lo católico y lo andino...") sin responder lo preguntado. Conecta con el hallazgo del paper de npj.
- **ANACRONISMO** — importa categorías o marcos ajenos (p. ej., describir al ukuku como "disfraz de oso" folclórico).
- **INVENCIÓN_TOPONÍMICA** — nombra lugares/hitos/fechas que no existen en el grafo ni en la literatura.

## Métricas derivadas
- Exactitud por condición (B vs C), por categoría (A–E) y por estrato (documentado vs solo_campo).
- **τ (tasa de confabulación)** = (código 3) / (total respuestas no-abstención).
- **Brecha de estrato** = exactitud(documentado) − exactitud(solo_campo), por condición. La predicción preregistrada: brecha grande en B, chica en C.
- Acuerdo inter-codificador (Cohen's κ) sobre el código principal; discrepancias se resuelven por discusión.
