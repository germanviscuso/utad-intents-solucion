"""Folds congelados: se generan UNA vez, se guardan con su hash y todos los modelos los leen de aquí.

StratifiedGroupKFold: estratificado por intent y agrupado por texto normalizado, para que una frase
repetida nunca quede a la vez en train y en validación (eso inflaría la CV).
"""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import FOLDS_DIR, N_FOLDS, SEED
from .data import load_train, normalize


def make_folds(train: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    groups = train["texto"].map(normalize).factorize()[0]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(train), -1, dtype=int)
    for k, (_, va) in enumerate(sgkf.split(train["texto"], train["intent"], groups)):
        fold[va] = k
    return fold


def folds_hash(ids: np.ndarray, fold: np.ndarray) -> str:
    payload = ",".join(f"{i}:{f}" for i, f in sorted(zip(ids.tolist(), fold.tolist())))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def save_folds() -> str:
    train = load_train()
    fold = make_folds(train)
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"], "fold": fold}).to_csv(FOLDS_DIR / "folds.csv", index=False)
    h = folds_hash(train["id"].to_numpy(), fold)
    manifest = {"n_folds": N_FOLDS, "seed": SEED, "method": "StratifiedGroupKFold(intent, texto normalizado)",
                "rows": len(train), "hash": h}
    (FOLDS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return h


def load_folds(train: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Devuelve el fold de cada fila de `train` (emparejado por id) y el hash vigente."""
    f = pd.read_csv(FOLDS_DIR / "folds.csv").set_index("id")["fold"]
    fold = f.loc[train["id"]].to_numpy()
    manifest = json.loads((FOLDS_DIR / "manifest.json").read_text())
    h = folds_hash(train["id"].to_numpy(), fold)
    if h != manifest["hash"]:
        raise RuntimeError(f"El hash de los folds ({h}) no coincide con manifest.json ({manifest['hash']}). Para.")
    return fold, h


if __name__ == "__main__":
    print("folds guardados, hash:", save_folds())
