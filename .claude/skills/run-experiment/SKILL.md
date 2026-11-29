---
name: run-experiment
description: Entrenar un modelo en los 5 folds congelados, o combinar varios en un ensemble, calcular la CV y apuntarla en EXPERIMENTS.md. Úsalo para cualquier entrenamiento, evaluación o ensemble.
argument-hint: "[modelo | ensemble exp1 exp2 ...]"
allowed-tools: Read, Write, Edit, Bash(uv run *), Bash(ls *), Bash(cat data/folds/manifest.json)
---

# run-experiment

Petición: $ARGUMENTS

Estado: `EXPERIMENTS.md` (léelo para no repetir configuraciones; añade filas). Folds vigentes:
!`cat data/folds/manifest.json 2>/dev/null || echo "SIN FOLDS: ejecuta antes kaggle-setup"`

1. **Antes de entrenar:** `uv run pytest -q` en verde. Si los folds no existen o su hash no coincide con el de las
   filas previas de `EXPERIMENTS.md`, para.
2. **Preentrenados:** si el modelo usa un encoder de Hugging Face, tiene que estar en la tabla de `COMPETITION.md`
   (nombre exacto, licencia, cita). Si no, añádelo antes.
3. **Modelo nuevo:** si no está en `intenciones.models`, añádelo al catálogo (una entrada, mismo contrato:
   probabilidades `(n, 60)` en el orden de `labels()`). TF-IDF siempre dentro del pipeline, para que se ajuste por fold.
4. **Entrenar:** `uv run python -m intenciones.train <modelo>`. Si tarda más de un par de minutos, en segundo plano
   con log propio. Guarda OOF y test en `data/preds/<exp>/`.
5. **Comparar** con el mejor anterior: CV OOF, media ± desviación por fold y **cuánto se parecen sus errores**
   (errores comunes, accuracy de la media de los dos). Un modelo distinto suma más que uno algo mejor pero parecido.
6. **Ensemble:** `uv run python -m intenciones.ensemble <exp> <exp> ...`. Compara media simple, media ponderada y
   stacking, **todas con CV anidada** (se ajusta en 4 folds y se mide en el 5.º). Con dos o tres modelos parecidos el
   stacking no suele ganar: apúntalo igual.
7. **Fila en `EXPERIMENTS.md`:** fecha, id, modelo o miembros del ensemble, hiperparámetros, tiempo, hash de folds,
   CV OOF (anidada si es un ensemble), media ± desv. por fold, «enviable» sí/no y una nota de lo aprendido.
8. Si la CV sube de golpe (más de un punto) o algo huele raro, pide revisión a `leakage-auditor` antes de seguir.
