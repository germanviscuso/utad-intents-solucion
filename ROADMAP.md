# ROADMAP

Regla del plan: lo que más CV sube por hora de cómputo; un trabajo pesado a la vez. El último día no se entrena nada
nuevo: se eligen los dos envíos finales.

## F0 · Preparar
- [x] Harness: CLAUDE.md, permisos, hook, subagentes, skills, ficheros de estado.
- [x] Paquete con uv, tests en verde.
- [x] `kaggle-setup`: datos y sha256, EDA, validación adversaria (AUC 0,514), folds congelados (`65aa7222e874b466`).

## F1 · Línea base (TF-IDF, CPU, segundos)
- [x] TF-IDF palabras + LR / SVM / NB; caracteres + LR / SVM; palabras + caracteres + SVM.
- [x] Primer ensemble de TF-IDF con CV anidada.

## F2 · Modelos de otra familia (embeddings de frase congelados)
- [x] e5-small, e5-base, e5-large, MiniLM, mpnet + regresión logística (e5-large: 0,8658, el mejor solo).
- [x] Errores comunes con el mejor TF-IDF: 1.300 de ~2.000 (e5-large).

## F3 · Ensemble
- [x] Media, hill climbing y stacking con todas las familias, CV anidada: `ens_todos9` 0,8786.
- [ ] Revisión de `leakage-auditor`.

## F4 · Envíos
- [ ] Primer envío (comprueba que CV y LB van juntos).
- [ ] Dos finales: el mejor por CV y uno robusto y distinto.
