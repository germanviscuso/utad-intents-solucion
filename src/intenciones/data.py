"""Carga de los CSV de la competición. Los textos se leen tal cual (sin convertir 'NA' o 'null' en nulos)."""
import pandas as pd

from .config import KAGGLE_DIR


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(KAGGLE_DIR / name, dtype={"texto": str}, keep_default_na=False)


def load_train() -> pd.DataFrame:
    return _read("train.csv")


def load_test() -> pd.DataFrame:
    return _read("test.csv")


def load_sample() -> pd.DataFrame:
    return _read("sample_submission.csv")


def labels(train: pd.DataFrame) -> list[str]:
    """Orden canónico de las clases: alfabético. Las columnas de todas las probabilidades siguen este orden."""
    return sorted(train["intent"].unique())


def normalize(text: str) -> str:
    """Normalización para detectar frases repetidas (no para entrenar)."""
    return " ".join(text.lower().split())
