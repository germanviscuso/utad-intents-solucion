"""Ensembles de experimentos ya entrenados (sólo combina probabilidades: tarda segundos).

    uv run python -m intenciones.ensemble tfidf_svm_wc emb_e5b_lr emb_mpnet_lr

Compara tres formas de combinar, todas medidas con CV anidada (lo que se ajusta se ajusta en 4 folds
y se mide en el 5.º, nunca en el mismo fold que se reporta):
  1. media simple de probabilidades;
  2. media ponderada con pesos elegidos por «hill climbing» (Caruana et al., 2004): se parte de nada y se va
     añadiendo, con repetición, el modelo que más sube la accuracy de la mezcla; el peso es cuántas veces entró;
  3. stacking: una regresión logística (el «juez») sobre las log-probabilidades OOF de todos los modelos.
Guarda la mejor como experimento nuevo en data/preds/<nombre>/ para poder enviarla.
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import PREDS_DIR
from .data import labels, load_train
from .folds import load_folds
from .metric import accuracy

EPS = 1e-7


def load(exp: str, fhash: str):
    d = PREDS_DIR / exp
    meta = json.loads((d / "meta.json").read_text())
    if meta["folds_hash"] != fhash:
        raise RuntimeError(f"{exp} se entrenó con otros folds ({meta['folds_hash']}): no es comparable")
    return np.load(d / "oof.npy"), np.load(d / "test.npy")


def fit_weights(P: np.ndarray, y: np.ndarray, steps: int = 30) -> np.ndarray:
    """Hill climbing de Caruana. P: (m, n, c). Devuelve pesos ≥ 0 que suman 1."""
    counts = np.zeros(P.shape[0])
    mix = np.zeros(P.shape[1:])
    for t in range(steps):
        cand = [((mix * t + p) / (t + 1)).argmax(1) == y for p in P]
        best = int(np.argmax([c.mean() for c in cand]))   # empate → el primero de la lista
        counts[best] += 1
        mix = (mix * t + P[best]) / (t + 1)
    return counts / counts.sum()


def stack_features(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P, EPS, 1)).transpose(1, 0, 2).reshape(P.shape[1], -1)


def main(exps: list[str], name: str | None):
    train = load_train()
    y = np.searchsorted(labels(train), train["intent"])
    fold, fhash = load_folds(train)
    O, T = zip(*(load(e, fhash) for e in exps))
    O, T = np.stack(O), np.stack(T)                      # (m, n, c)
    K = fold.max() + 1

    for e, o in zip(exps, O):
        print(f"  {e:28s} CV {accuracy(y, o.argmax(1)):.4f}")

    # 1. media simple (no se ajusta nada: no hace falta anidar)
    mean_oof = O.mean(0)
    res = {"media": (accuracy(y, mean_oof.argmax(1)), mean_oof, T.mean(0), None)}

    # 2. media ponderada (hill climbing), anidada
    w_oof = np.zeros_like(mean_oof); ws = []
    for k in range(K):
        w = fit_weights(O[:, fold != k], y[fold != k]); ws.append(w)
        w_oof[fold == k] = np.tensordot(w, O[:, fold == k], axes=1)
    w_all = fit_weights(O, y)
    res["ponderada"] = (accuracy(y, w_oof.argmax(1)), w_oof, np.tensordot(w_all, T, axes=1), w_all)

    # 3. stacking con regresión logística, anidado
    X, Xt = stack_features(O), stack_features(T)
    s_oof = np.zeros_like(mean_oof)
    for k in range(K):
        judge = LogisticRegression(C=0.01, max_iter=3000).fit(X[fold != k], y[fold != k])
        s_oof[fold == k] = judge.predict_proba(X[fold == k])
    judge = LogisticRegression(C=0.01, max_iter=3000).fit(X, y)
    res["stacking_lr"] = (accuracy(y, s_oof.argmax(1)), s_oof, judge.predict_proba(Xt), None)

    print(f"  pesos por fold: {[np.round(w, 2).tolist() for w in ws]}")
    for k, (acc, *_rest) in res.items():
        print(f"  {k:12s} CV anidada {acc:.4f}")

    # errores: cuántos comparten los modelos (cuanto menos se parezcan, más suma el ensemble)
    wrong = O.argmax(2) != y
    print(f"  errores por modelo: {wrong.sum(1).tolist()} · en todos a la vez: {int(wrong.all(0).sum())}")

    best = max(res, key=lambda k: res[k][0])
    acc, oof, test, w = res[best]
    name = name or "ens_" + "+".join(exps) + f"_{best}"
    out = PREDS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof.astype(np.float32)); np.save(out / "test.npy", test.astype(np.float32))
    meta = {"exp": name, "members": exps, "method": best, "cv": acc, "folds_hash": fhash,
            "weights": None if w is None else np.round(w, 4).tolist(),
            "all": {k: round(v[0], 4) for k, v in res.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--name")
    a = ap.parse_args()
    main(a.exps, a.name)
