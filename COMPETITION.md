# COMPETITION

Lo mantiene el skill `kaggle-setup` (y `kaggle-strategist`). Reglas copiadas tal cual; la interpretación va aparte.

## Ficha

| | |
|---|---|
| Competición | `utad-dl-2026-intenciones` (Kaggle Community, privada, por invitación) |
| Tarea | clasificar mensajes cortos en español en 60 intents |
| Métrica | Categorization Accuracy |
| Envío | CSV `id,intent`, 2.974 filas |
| Reparto del test | 40 % público, 60 % privado (estratificado por intent) |
| Envíos | 10 al día, 2 finales |
| Nota | por umbrales del LB privado: `base_submission` → 6, `mid_submission` → 8, `top_submission` → 10 |
| Fechas | *(copiar de Overview → Timeline al empezar: apertura, cierre en UTC y en Madrid)* |

## Reglas (literal)

*(Pegar aquí el texto de la pestaña **Rules** con su enlace al empezar.)* Puntos clave para este repo:

1. Competición individual; código privado mientras dure.
2. Preentrenados públicos y gratuitos permitidos, citados con nombre exacto y licencia.
3. Prohibido MASSIVE (cualquier idioma o copia) y cualquier fuente con estos mensajes o sus etiquetas.
4. Nada de etiquetar el test, ni a mano ni con APIs de LLM.
5. El envío final se tiene que poder regenerar con el código del repo.

## Datos

| Fichero | Filas | Columnas | sha256 (16) |
|---|---|---|---|
| `train.csv` | 13.547 | `id, texto, escenario, intent` | `5907fc0ddeff9392` |
| `test.csv` | 2.974 | `id, texto` | `69f0f600ec342166` |
| `sample_submission.csv` | 2.974 | `id, intent` | `1d533c186d0984e6` |

Textos leídos con `keep_default_na=False`. En minúsculas, sin puntuación final.

## EDA

- **60 intents en 18 escenarios.** La más frecuente, `calendar_set` (941 frases, 6,9 %); las más raras,
  `cooking_query` (6), `music_dislikeness` (16) y `audio_volume_other` (18).
- **Longitud:** 7,2 palabras de media, mediana 7, máximo 32. Frases cortas: los n-gramas de caracteres ayudan con
  la morfología y las faltas.
- **Frases repetidas:** 461 en train (texto normalizado); 27 de ellas con intents distintas (ruido de etiqueta).
  156 frases de test aparecen también en train.
- **Ruido:** hay etiquetas dudosas («no es posible» → `weather_query`). No se corrigen: se aprende a vivir con ello.
- **Pares que más se confunden** (OOF de `tfidf_svm_wc`, errores en ambos sentidos): `general_quirky` / `qa_factoid`
  (121), `calendar_query` / `calendar_set` (82), `general_quirky` / `news_query` (50), `play_music` / `play_radio`
  (46), `transport_query` / `transport_ticket` (39). `general_quirky` es el cajón de sastre.
- **Clase mayoritaria** (el `sample_submission`): 0,0703 de accuracy en test.

## Validación adversaria

TF-IDF de palabras (1-2) + regresión logística distinguiendo train de test, CV de 5: **AUC 0,514**. Train y test se
parecen: unos folds aleatorios (estratificados) imitan bien al LB.

## Folds

`StratifiedGroupKFold(5, shuffle=True, random_state=42)`, estratificado por `intent` y agrupado por texto
normalizado (las 461 repetidas caen siempre en el mismo fold). Todas las clases en todos los folds.
Hash vigente: **`65aa7222e874b466`** (`data/folds/manifest.json`). Revisado por `leakage-auditor`.

## Métrica

`intenciones.metric.accuracy`, con casos a mano en `tests/test_metric.py`. Suelos en CV: clase mayoritaria ≈ 0,07;
TF-IDF + regresión logística 0,8167.

## Preentrenados

| Clave | Nombre exacto en Hugging Face | Licencia | Cita |
|---|---|---|---|
| `e5s` | `intfloat/multilingual-e5-small` | MIT | L. Wang et al., «Multilingual E5 Text Embeddings: A Technical Report», arXiv:2402.05672 (2024) |
| `e5b` | `intfloat/multilingual-e5-base` | MIT | ídem |
| `e5l` | `intfloat/multilingual-e5-large` | MIT | ídem |
| `minilm` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | N. Reimers e I. Gurevych, «Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation», EMNLP 2020 |
| `mpnet` | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Apache-2.0 | ídem |

Se cargan en `safetensors` a través de `sentence-transformers`. Son encoders de propósito general, sin cabeza de
clasificación de intenciones.

## Dudas para el profesor

*(ninguna abierta)*

## Decisiones

- Validación por folds estratificados y agrupados por texto: AUC adversaria ≈ 0,5.
- Test = media de las probabilidades de los 5 modelos de fold.
- Ensembles medidos siempre con CV anidada.
