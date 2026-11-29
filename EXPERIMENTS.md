# EXPERIMENTS

Una fila por experimento evaluado en los **5 folds congelados**. La actualiza el skill `run-experiment`.
Métrica: accuracy sobre las OOF completas (`intenciones.metric`); además, media ± desviación de los 5 folds.
Los ensembles se miden con **CV anidada** (pesos y juez ajustados en 4 folds, medidos en el 5.º).

Folds: hash de `data/folds/manifest.json` en la columna `Folds`. Si cambia, las filas anteriores dejan de ser
comparables. Predicciones en `data/preds/<exp>/` (OOF y test, 60 probabilidades). Todo en CPU (2 núcleos).

| Fecha | Exp | Modelo / miembros | Hiperparámetros | Tiempo | Folds | CV OOF | Media ± desv. por fold | Enviable | Notas |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 | tfidf_lr_word | TF-IDF palabras (1-2) + LogisticRegression | C=20, sublinear_tf | 2,2 min | 65aa7222e874b466 | **0,8167** | 0,8167 ± 0,0043 (0,8228 · 0,8156 · 0,8182 · 0,8173 · 0,8096) | sí | Línea base. Suelo del LB: base_submission es esto. |
| 2026-11-29 | tfidf_svm_word | TF-IDF palabras (1-2) + LinearSVC calibrado | C=0,5, calibración sigmoide cv=3 | 9 s | 65aa7222e874b466 | **0,8127** | 0,8127 ± 0,0056 (0,8195 · 0,8130 · 0,8098 · 0,8173 · 0,8037) | sí | Más rápido que LR y casi igual. |
| 2026-11-29 | tfidf_nb_word | TF-IDF palabras (1-2) + ComplementNB | alpha=0,3 | 1 s | 65aa7222e874b466 | **0,7643** | 0,7643 ± 0,0077 (0,7626 · 0,7584 · 0,7732 · 0,7731 · 0,7542) | sí | Débil solo, pero probabilidades muy planas: el hill climbing lo usa como «suavizador». |
| 2026-11-29 | tfidf_lr_char | TF-IDF char_wb (2-5) + LogisticRegression | C=20, min_df=2 | 2,2 min | 65aa7222e874b466 | **0,8276** | 0,8276 ± 0,0074 (0,8291 · 0,8229 · 0,8389 · 0,8303 · 0,8170) | sí | Los n-gramas de caracteres ayudan con morfología y faltas. |
| 2026-11-29 | tfidf_svm_char | TF-IDF char_wb (2-5) + LinearSVC calibrado | C=0,5 | 24 s | 65aa7222e874b466 | **0,8305** | 0,8305 ± 0,0025 (0,8291 · 0,8281 · 0,8327 · 0,8343 · 0,8284) | sí |  |
| 2026-11-29 | tfidf_svm_wc | TF-IDF palabras + caracteres + LinearSVC calibrado | C=0,3 | 29 s | 65aa7222e874b466 | **0,8385** | 0,8385 ± 0,0050 (0,8354 · 0,8359 · 0,8408 · 0,8472 · 0,8332) | sí | Mejor TF-IDF. 2.188 errores. |
| 2026-11-29 | ens_tfidf | media de svm_wc, lr_char, lr_word, nb_word | hill climbing (30 pasos) | segundos (sólo combina) | 65aa7222e874b466 | **0,8428** | anidada · media 0,8411 · hill climbing 0,8428 · stacking 0,8408 | sí | Sólo TF-IDF: +0,4 puntos. Modelos demasiado parecidos (1.458 errores comunes). |
| 2026-11-29 | emb_minilm_lr | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + LR | C=10, embeddings normalizados | 2,6 min | 65aa7222e874b466 | **0,8073** | 0,8073 ± 0,0074 (0,8143 · 0,8174 · 0,8020 · 0,8044 · 0,7982) | sí | El encoder más flojo. |
| 2026-11-29 | emb_e5s_lr | `intfloat/multilingual-e5-small` + LR | prefijo «query: », C=10 | 2,6 min | 65aa7222e874b466 | **0,8381** | 0,8381 ± 0,0062 (0,8394 · 0,8351 · 0,8415 · 0,8465 · 0,8280) | sí | Igual que el mejor TF-IDF, pero con errores distintos: con svm_wc, 0,859 anidada. |
| 2026-11-29 | emb_mpnet_lr | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` + LR | C=10 | 4,4 min | 65aa7222e874b466 | **0,8359** | 0,8359 ± 0,0060 (0,8339 · 0,8373 · 0,8448 · 0,8373 · 0,8262) | sí |  |
| 2026-11-29 | emb_e5b_lr | `intfloat/multilingual-e5-base` + LR | prefijo «query: », C=10 | 5,2 min | 65aa7222e874b466 | **0,8546** | 0,8546 ± 0,0056 (0,8627 · 0,8495 · 0,8585 · 0,8546 · 0,8476) | sí | mid_submission es esto. |
| 2026-11-29 | emb_e5l_lr | `intfloat/multilingual-e5-large` + LR | prefijo «query: », C=10 | 19,3 min | 65aa7222e874b466 | **0,8658** | 0,8658 ± 0,0066 (0,8645 · 0,8650 · 0,8729 · 0,8720 · 0,8546) | sí | Mejor modelo solo. 1.818 errores. Unos 30 min en 2 CPU (casi todo, codificar). |
| 2026-11-29 | ens_svm_e5b | tfidf_svm_wc + emb_e5b_lr | hill climbing; pesos ≈ 0,4 / 0,6 | segundos (sólo combina) | 65aa7222e874b466 | **0,8677** | anidada · media 0,8663 · hill climbing 0,8677 · stacking 0,8663 | sí | Errores comunes 1.382. |
| 2026-11-29 | ens_svm_e5b_mpnet | tfidf_svm_wc + emb_e5b_lr + emb_mpnet_lr | media simple | segundos (sólo combina) | 65aa7222e874b466 | **0,8710** | anidada · media 0,8710 · hill climbing 0,8691 · stacking 0,8674 | sí | top_submission es esto. |
| 2026-11-29 | ens_todos | los 8 modelos sin e5-large | hill climbing | segundos (sólo combina) | 65aa7222e874b466 | **0,8741** | anidada · media 0,8719 · hill climbing 0,8741 · stacking 0,8609 | sí | Stacking peor (0,861): con 8 modelos el juez sobreajusta. |
| 2026-11-29 | ens_svm_e5l | tfidf_svm_wc + emb_e5l_lr | stacking LR (C=0,01) sobre log-probabilidades | segundos (sólo combina) | 65aa7222e874b466 | **0,8745** | anidada · media 0,8718 · hill climbing 0,8741 · stacking 0,8745 | sí | Dos familias bastan: +0,9 sobre e5-large solo. Errores comunes 1.300. |
| 2026-11-29 | ens_svm_e5l_e5b_mpnet | svm_wc + e5l + e5b + mpnet | hill climbing | segundos (sólo combina) | 65aa7222e874b466 | **0,8769** | anidada · media 0,8761 · hill climbing 0,8769 · stacking 0,8711 | sí |  |
| 2026-11-29 | ens_todos9 | los 9 modelos | hill climbing; pesos ≈ nb 0,6 · e5l 0,2 · mpnet 0,07 · resto ≤ 0,07 | segundos (sólo combina) | 65aa7222e874b466 | **0,8786** | anidada · media 0,8758 · hill climbing 0,8786 · stacking 0,8640 | sí | **Mejor CV: envío final propuesto.** Errores comunes a los 9: 782. |
