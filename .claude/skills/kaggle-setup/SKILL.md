---
name: kaggle-setup
description: Preparar la competición de intenciones — ficha y reglas literales, descarga de datos, EDA, validación adversaria, folds congelados y métrica comprobada. Todo queda en COMPETITION.md. Úsalo al empezar, o cuando cambien las reglas o los datos.
allowed-tools: Read, Write, Edit, WebFetch, Bash(kaggle competitions *), Bash(uv run *), Bash(ls *), Bash(unzip *), Bash(shasum *)
---

# kaggle-setup

Slug: `utad-dl-2026-intenciones`. Estado: `COMPETITION.md` (lo lees y lo actualizas).

Credenciales: el CLI de Kaggle ya está autenticado por el alumno. **No las leas ni las imprimas** (`.env`,
`~/.kaggle/`). Si `kaggle competitions files <slug>` falla por autenticación, díselo y para.

1. **Ficha** (`kaggle competitions list -s intenciones` y la página de la competición): fechas en UTC y en Madrid,
   métrica, formato del envío, envíos diarios y finales, reparto público/privado y las tres referencias de nota
   (`base`, `mid`, `top`) con su puntuación. Actualiza `ROADMAP.md` con las fechas reales.
2. **Reglas literales**, con enlace: datos externos, preentrenados, APIs de LLM, uso de IA, envíos finales.
   Copia el texto tal cual; tu interpretación va aparte.
3. **Datos:** `kaggle competitions download <slug> -p data/kaggle/ --unzip`. Inventario (filas, columnas),
   sha256 de cada fichero. Lee los textos con `keep_default_na=False`.
4. **EDA** (en `COMPETITION.md`, con números):
   - reparto de las 60 intents y de los escenarios (la clase más rara y la más frecuente);
   - longitud de los textos en palabras;
   - **frases repetidas** dentro de train y entre train y test, y si alguna repetida tiene intents distintas;
   - pares de intents que se confunden por el nombre (p. ej. `calendar_query` / `calendar_set`).
5. **Validación adversaria:** ¿se distingue train de test? TF-IDF + regresión logística, AUC con CV. ≈ 0,5 → los folds
   aleatorios imitan al LB. Si no, busca qué separa y avisa.
6. **Folds congelados:** `uv run python -m intenciones.folds` (una sola vez). Comprueba con `leakage-auditor`:
   repetidas en el mismo fold, todas las clases en todos los folds. Apunta el hash.
7. **Métrica:** `uv run pytest tests/test_metric.py`. Suelos en CV: clase mayoritaria y TF-IDF + LR.
8. **Dudas para el profesor:** lista numerada en `COMPETITION.md`. Lo dudoso no entra en un envío.
9. Resumen corto para el alumno: qué permiten las reglas, cierre, validación elegida y por dónde empezar.
