# CLAUDE.md — intenciones

Competición privada de Kaggle `utad-dl-2026-intenciones` (bonus track de Deep Learning, U-Tad). Compito **de forma
individual**. Tarea: dado un mensaje corto en español dirigido a un asistente de voz («ponme una alarma a las siete»),
predecir su **intención** entre **60 clases** (`alarm_set`, `weather_query`, `play_music`…). Métrica: **accuracy**.

La nota sale de umbrales del LB privado: por debajo de `base_submission`, suspenso; entre `base` y `mid`, un 6; entre
`mid` y `top`, un 8; **por encima de `top_submission`, un 10**. Objetivo: superar `top` con un **ensemble** de modelos,
con el código en este repo y una CV local que lo respalde.

Estado vivo (léelo antes de proponer nada): `COMPETITION.md` (reglas literales, datos, EDA, dudas),
`ROADMAP.md` (fases), `EXPERIMENTS.md` (CV de cada modelo), `SUBMISSIONS.md` (envíos).

## Entorno

- Python con `uv` (`uv sync`, `uv run ...`). Nada de `pip install` suelto. Código en `src/intenciones/`, tests en
  `tests/`, estilo con `ruff`.
- Portátil sin GPU dedicada: primero lo que corre en CPU (TF-IDF, embeddings congelados). **Un trabajo pesado a la
  vez**; lo largo se lanza en segundo plano con log propio.
- Comandos: `uv run python -m intenciones.folds` (sólo una vez), `uv run python -m intenciones.train <modelo>`,
  `uv run python -m intenciones.ensemble <exp> <exp> ...`, `uv run python -m intenciones.submission <exp>`.

## Reglas innegociables

1. **Folds congelados.** `StratifiedGroupKFold` de 5 folds, semilla 42, estratificado por `intent` y agrupado por
   texto normalizado (las frases repetidas van al mismo fold). Se generan **una vez** en `data/folds/` con su hash y
   todos los modelos los leen de ahí. Si el hash cambia, las filas previas de `EXPERIMENTS.md` dejan de ser comparables.
2. **Decisiones por CV local** (accuracy sobre las OOF), nunca por el LB público: sólo es el 40 % del test.
3. **Nunca `kaggle competitions submit` sin mi OK explícito para ese envío concreto.** Todo lo demás (entrenar,
   evaluar, preparar y validar el fichero) puedes avanzarlo solo.
4. **Las reglas de la competición mandan.** Prohibido usar el dataset original (MASSIVE, Amazon) o cualquier copia o
   traducción suya, y prohibido buscar la fuente para recuperar etiquetas de test. Nada de APIs de LLM para
   etiquetar. **Lo dudoso no se descarta**: va a `COMPETITION.md` («Dudas para el profesor») y no entra en un envío
   hasta que se resuelva.
5. **Preentrenados: sólo públicos y gratuitos**, cada uno con su **nombre exacto en Hugging Face, licencia y cita** en
   `COMPETITION.md`. Sólo se cargan pesos en `safetensors`; nunca se deserializan ficheros pickle de terceros.
6. **Secretos sólo en `.env`** (en `.gitignore`): no se leen, imprimen ni copian. Tampoco `~/.kaggle/`. Los datos
   viven en `data/` y los envíos en `submissions/`: nunca en git.
7. **Git:** commits locales sí, pequeños y con mensaje claro; **`git push` sólo con mi OK**.

## Invariantes técnicos (los vigila `leakage-auditor`)

- **OOF limpias:** cada modelo de fold sólo predice su fold de validación. Nada que se ajuste (hiperparámetros, pesos
  del ensemble, el juez del stacking) se elige mirando el mismo fold que luego se reporta: CV anidada (ajustar en 4,
  medir en el 5.º).
- **Test = media de las probabilidades de los 5 modelos de fold.**
- **Columnas de probabilidad en orden alfabético de `intent`** (`intenciones.data.labels`), en todos los modelos.
- **Envío:** `id,intent`, 2.974 ids únicos e iguales a los de `test.csv` (emparejados por id, no por posición), sólo
  intents que existan en train, sin nulos. Se valida con `intenciones.submission.validate_submission`.
- Los textos se leen como texto sin normalizar (`keep_default_na=False`).

## Cómo trabajar

- **Respóndeme siempre en castellano**, aunque el material o las herramientas estén en inglés.
- Skills: `kaggle-setup` (ficha, datos, EDA, folds), `run-experiment` (entrenar, evaluar, ensemble),
  `kaggle-submit` (validar, pedir OK, enviar, registrar). Agentes: `kaggle-strategist` (reglas, envíos, plan),
  `leakage-auditor` (folds, OOF, métrica, envío) y `ensembler` (busca modelos que se equivoquen distinto).
- Antes de entrenar: `uv run pytest` en verde. Cada resultado va a `EXPERIMENTS.md` con el hash de los folds.
- Al añadir un modelo, mide **cuánto se parecen sus errores** a los del mejor: uno distinto suma más al ensemble que
  uno algo mejor pero parecido.
- Ante algo irreversible o que gaste un recurso escaso (envío, `git push`, borrar datos): preparar, explicar y
  **parar a preguntar**.
