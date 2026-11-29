"""Entrena un modelo del catálogo en los 5 folds congelados.

    uv run python -m intenciones.train tfidf_svm_wc

Guarda en data/preds/<exp>/: oof.npy (probabilidades fuera de fold, una fila por fila de train),
test.npy (media de las probabilidades de los 5 modelos de fold) y meta.json (CV, folds, tiempo, hash).
"""
import argparse
import json
import time

import numpy as np

from . import models
from .config import PREDS_DIR
from .data import labels, load_test, load_train
from .folds import load_folds
from .metric import accuracy, fold_scores


def run(name: str) -> dict:
    t0 = time.time()
    train, test = load_train(), load_test()
    classes = labels(train)
    y = np.searchsorted(classes, train["intent"])
    fold, fhash = load_folds(train)
    spec = models.get(name)

    if spec.kind == "emb":
        E = models.embed(train["texto"].tolist() + test["texto"].tolist(), spec.encoder)
        Xtr, Xte = E[: len(train)], E[len(train):]
    else:
        Xtr, Xte = train["texto"].to_numpy(), test["texto"].to_numpy()

    oof = np.zeros((len(train), len(classes)), dtype=np.float32)
    pte = np.zeros((len(test), len(classes)), dtype=np.float32)
    for k in range(fold.max() + 1):
        tr, va = fold != k, fold == k
        m = spec.make().fit(Xtr[tr], y[tr])
        assert list(m.classes_) == list(range(len(classes))), "faltan clases en un fold"
        oof[va] = m.predict_proba(Xtr[va])
        pte += m.predict_proba(Xte) / (fold.max() + 1)
        print(f"  fold {k}: {accuracy(y[va], oof[va].argmax(1)):.4f}", flush=True)

    scores = fold_scores(y, oof, fold)
    meta = {"exp": name, "cv": accuracy(y, oof.argmax(1)), "fold_mean": float(np.mean(scores)),
            "fold_std": float(np.std(scores)), "folds": [round(s, 4) for s in scores],
            "folds_hash": fhash, "seconds": round(time.time() - t0, 1)}
    out = PREDS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof)
    np.save(out / "test.npy", pte)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help=f"uno o varios de: {models.available()}")
    for name in ap.parse_args().models:
        run(name)
