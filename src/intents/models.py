"""Catálogo de modelos. Cada entrada sabe entrenarse con textos y devolver probabilidades (n, 60)
con las columnas en el orden de `data.labels()`.

Dos familias muy distintas, a propósito: un ensemble gana cuando sus modelos se equivocan en cosas distintas.
- TF-IDF (palabras y n-gramas de caracteres) + clasificador lineal: rápido, en CPU, sólo ve la forma.
- Embeddings de frase preentrenados (congelados) + regresión logística: ve el significado.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from .config import EMB_DIR, SEED


def _word():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def _char():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)


def _svm(C):
    return CalibratedClassifierCV(LinearSVC(C=C, random_state=SEED), cv=3)


TFIDF = {
    "tfidf_lr_word": lambda: make_pipeline(_word(), LogisticRegression(C=20, max_iter=3000)),
    "tfidf_svm_word": lambda: make_pipeline(_word(), _svm(0.5)),
    "tfidf_nb_word": lambda: make_pipeline(_word(), ComplementNB(alpha=0.3)),
    "tfidf_lr_char": lambda: make_pipeline(_char(), LogisticRegression(C=20, max_iter=3000)),
    "tfidf_svm_char": lambda: make_pipeline(_char(), _svm(0.5)),
    "tfidf_svm_wc": lambda: make_pipeline(make_union(_word(), _char()), _svm(0.3)),
}

# Preentrenados: públicos, gratuitos y citados en COMPETITION.md (nombre exacto en Hugging Face).
ENCODERS = {
    "e5s": ("intfloat/multilingual-e5-small", "query: "),
    "e5b": ("intfloat/multilingual-e5-base", "query: "),
    "e5l": ("intfloat/multilingual-e5-large", "query: "),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
}


def embed(texts: list[str], key: str, batch_size: int = 64) -> np.ndarray:
    """Embeddings normalizados, con caché en data/emb/ (clave: modelo + hash de los textos)."""
    name, prefix = ENCODERS[key]
    h = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:12]
    path = EMB_DIR / f"{key}_{h}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer  # import perezoso: torch tarda en cargar

    model = SentenceTransformer(name)
    E = model.encode([prefix + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=True).astype(np.float32)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, E)
    return E


@dataclass
class Spec:
    kind: str                       # "text" (recibe textos) o "emb" (recibe embeddings)
    make: Callable
    encoder: str | None = None


def get(name: str) -> Spec:
    if name in TFIDF:
        return Spec("text", TFIDF[name])
    if name.startswith("emb_") and name.endswith("_lr"):        # p. ej. emb_e5b_lr
        key = name[4:-3]
        return Spec("emb", lambda: LogisticRegression(C=10, max_iter=3000), encoder=key)
    raise KeyError(f"Modelo desconocido: {name}. Disponibles: {available()}")


def available() -> list[str]:
    return list(TFIDF) + [f"emb_{k}_lr" for k in ENCODERS]
