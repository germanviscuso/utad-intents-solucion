---
name: kaggle-submit
description: Generar y validar un envío (id,intent con los 2.974 ids de test), pedir OK al alumno, enviarlo a Kaggle, registrarlo con su CV en SUBMISSIONS.md y proponer los 2 envíos finales.
argument-hint: "[exp]"
disable-model-invocation: true
allowed-tools: Read, Write, Edit, Bash(uv run *), Bash(kaggle competitions submissions *), Bash(kaggle competitions leaderboard *), Bash(git log *), Bash(git rev-parse *)
---

# kaggle-submit

Experimento a enviar: $ARGUMENTS (si viene vacío, propón el mejor «enviable» de `EXPERIMENTS.md`).
Commit actual: !`git rev-parse --short HEAD 2>/dev/null || echo "sin commits"`

Estado: `SUBMISSIONS.md` (lo lees para contar envíos y no repetir predicciones; añades filas). Reglas:
`COMPETITION.md`. Slug: `utad-dl-2026-intenciones`.

1. **Sólo experimentos con CV registrada** en `EXPERIMENTS.md` con el hash de folds vigente y marcados «enviables».
2. **Cumplimiento** contra `COMPETITION.md`: nada del dataset original ni de APIs de LLM; preentrenados públicos y
   citados; ninguna duda pendiente afecta a este envío. Si algo falla, **no se envía**.
3. **Generar y validar:** `uv run python -m intenciones.submission <exp>` → `submissions/<exp>.csv`. Si el sha256 de
   las predicciones ya está en `SUBMISSIONS.md`, no se repite.
4. **Contar los envíos de hoy** (`kaggle competitions submissions <slug>`). El día de Kaggle es UTC.
5. **Pedir OK al alumno** con: experimento, CV [media ± desv.], diferencia con el mejor envío, % de predicciones que
   cambian frente a él y el mensaje propuesto. **Sin un «sí» explícito para este envío concreto no hay envío.**
6. Mensaje: `<exp> | CV <valor> | <commit>`. Enviar con
   `kaggle competitions submit <slug> -f submissions/<exp>.csv -m "<mensaje>" --wait`.
   (El hook `guard_submit.py` bloquea el comando si falta el fichero, la fila en `EXPERIMENTS.md` o la CV.)
7. Recoger la puntuación pública y añadir la fila a `SUBMISSIONS.md`, con la diferencia LB − CV, situada frente a
   `base`, `mid` y `top`. Si CV y LB dejan de ir en la misma dirección, avisa antes de gastar más envíos.
8. **No perseguir el LB público** (40 % del test): decide la CV.
9. **Envíos finales:** propón dos, el mejor por CV y uno robusto y distinto, con el motivo. Decide el alumno y los
   marca él en Kaggle.
