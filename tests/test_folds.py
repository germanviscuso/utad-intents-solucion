import numpy as np
import pandas as pd

from intenciones.data import normalize
from intenciones.folds import folds_hash, make_folds


def toy():
    rows = []
    for c in range(6):
        for i in range(20):
            rows.append((c * 100 + i, f"frase {i % 12} de la clase {c}", f"intent_{c}"))
    return pd.DataFrame(rows, columns=["id", "texto", "intent"])


def test_cada_fila_en_un_fold():
    tr = toy()
    f = make_folds(tr)
    assert (f >= 0).all() and set(f) == set(range(5))


def test_frases_repetidas_en_el_mismo_fold():
    tr = toy()
    f = make_folds(tr)
    g = tr.assign(fold=f, key=tr["texto"].map(normalize)).groupby("key")["fold"].nunique()
    assert (g == 1).all()


def test_estratificado():
    tr = toy()
    f = make_folds(tr)
    counts = pd.crosstab(tr["intent"], f)
    assert (counts > 0).all().all()


def test_hash_estable_e_independiente_del_orden():
    tr = toy()
    f = make_folds(tr)
    h1 = folds_hash(tr["id"].to_numpy(), f)
    perm = np.random.default_rng(0).permutation(len(tr))
    assert folds_hash(tr["id"].to_numpy()[perm], f[perm]) == h1
    assert make_folds(tr).tolist() == f.tolist()
