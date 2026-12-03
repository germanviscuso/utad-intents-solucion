# Intenciones · solución de referencia

Solución de referencia del bonus track de IA agéntica (Deep Learning, U-Tad, 2026): el harness completo de Claude Code
y el código que el agente escribe siguiendo la guía del repo plantilla, con los resultados reales en `EXPERIMENTS.md`.

> El **repo plantilla** ([utad-intenciones-plantilla](https://github.com/germanviscuso/utad-intenciones-plantilla)) trae sólo
> la guía; este repo es el estado al que se llega siguiéndola.

## Qué hay

| Pieza | Dónde |
|---|---|
| Memoria del proyecto | `CLAUDE.md` |
| Permisos y hook | `.claude/settings.json`, `.claude/hooks/guard_submit.py` |
| Subagentes | `.claude/agents/` — `kaggle-strategist`, `leakage-auditor`, `ensembler` |
| Skills | `.claude/skills/` — `kaggle-setup`, `run-experiment`, `kaggle-submit` |
| Estado | `COMPETITION.md`, `ROADMAP.md`, `EXPERIMENTS.md`, `SUBMISSIONS.md` |
| Código | `src/intenciones/` — `folds`, `metric`, `models`, `train`, `ensemble`, `submission` |
| Tests | `tests/` |

## Reproducir

```bash
uv sync
kaggle competitions download utad-dl-2026-intenciones -p data/kaggle/ --unzip
uv run pytest -q
uv run python -m intenciones.folds                     # regenera folds.csv; el hash debe ser 65aa7222e874b466
uv run python -m intenciones.train tfidf_svm_wc tfidf_lr_char tfidf_lr_word tfidf_nb_word
uv run python -m intenciones.train emb_e5s_lr emb_minilm_lr emb_e5b_lr emb_mpnet_lr emb_e5l_lr
uv run python -m intenciones.ensemble tfidf_svm_wc tfidf_lr_char tfidf_lr_word tfidf_nb_word \
    emb_e5s_lr emb_minilm_lr emb_e5b_lr emb_mpnet_lr emb_e5l_lr --name ens_todos9
uv run python -m intenciones.submission ens_todos9     # submissions/ens_todos9.csv
```

Todo corre en CPU. Los modelos TF-IDF tardan de segundos a dos minutos; cada encoder de embeddings, unos minutos la
primera vez (luego queda en caché en `data/emb/`).

## Resultados (CV, 5 folds)

| Modelo | CV |
|---|---|
| TF-IDF palabras + regresión logística | 0,8167 |
| TF-IDF palabras + caracteres + SVM | 0,8385 |
| `multilingual-e5-base` + LR | 0,8546 |
| `multilingual-e5-large` + LR | 0,8658 |
| SVM TF-IDF + e5-large (stacking, CV anidada) | 0,8745 |
| Los 9 modelos (hill climbing, CV anidada) | **0,8786** |

Detalle en `EXPERIMENTS.md`. En CPU (2 núcleos) todo junto tarda menos de una hora, casi todo en codificar con e5-large.

## Datos

Derivados de MASSIVE (Amazon Science), locale es-ES, CC BY 4.0: J. FitzGerald et al., arXiv:2204.08582 (2022).
