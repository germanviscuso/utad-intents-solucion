"""Genera y valida el CSV de envío de un experimento.

    uv run python -m intenciones.submission <exp>

Escribe submissions/<exp>.csv con columnas id,intent y lo valida contra test.csv y sample_submission.csv.
No envía nada: el envío lo hace el skill kaggle-submit, y sólo con OK explícito.
"""
import hashlib
import sys

import numpy as np
import pandas as pd

from .config import PREDS_DIR, SUBMISSIONS_DIR
from .data import labels, load_sample, load_test, load_train


def validate_submission(sub: pd.DataFrame, test: pd.DataFrame, classes: list[str]) -> list[str]:
    """Lista de problemas (vacía = válido)."""
    errs = []
    if list(sub.columns) != ["id", "intent"]:
        errs.append(f"columnas {list(sub.columns)} != ['id', 'intent']")
        return errs
    if len(sub) != len(test):
        errs.append(f"{len(sub)} filas, test tiene {len(test)}")
    if sub["id"].duplicated().any():
        errs.append("ids repetidos")
    if set(sub["id"]) != set(test["id"]):
        errs.append("el conjunto de ids no es el de test.csv")
    if sub["intent"].isna().any():
        errs.append("hay intents vacíos")
    bad = set(sub["intent"]) - set(classes)
    if bad:
        errs.append(f"intents que no existen en train: {sorted(bad)[:5]}")
    return errs


def make(exp: str) -> pd.DataFrame:
    train, test, sample = load_train(), load_test(), load_sample()
    classes = labels(train)
    proba = np.load(PREDS_DIR / exp / "test.npy")
    sub = pd.DataFrame({"id": test["id"], "intent": np.array(classes)[proba.argmax(1)]})
    errs = validate_submission(sub, test, classes)
    if sub["id"].dtype != sample["id"].dtype:
        errs.append("el tipo de id no coincide con sample_submission.csv")
    if errs:
        raise ValueError("Envío NO válido: " + "; ".join(errs))
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    path = SUBMISSIONS_DIR / f"{exp}.csv"
    sub.to_csv(path, index=False)
    sha = hashlib.sha256(sub.sort_values("id").to_csv(index=False).encode()).hexdigest()
    print(f"{path} válido · {len(sub)} filas · sha256 de las predicciones {sha}")
    return sub


if __name__ == "__main__":
    make(sys.argv[1])
