"""Rutas y constantes del proyecto. Todo lo demás las importa de aquí."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KAGGLE_DIR = DATA / "kaggle"          # lo que baja `kaggle competitions download`
FOLDS_DIR = DATA / "folds"            # folds congelados + manifest.json
PREDS_DIR = DATA / "preds"            # OOF y test de cada experimento
EMB_DIR = DATA / "emb"                # caché de embeddings
SUBMISSIONS_DIR = ROOT / "submissions"

SLUG = "utad-dl-2026-intenciones"     # cámbialo si el profesor usa otro
N_FOLDS = 5
SEED = 42
N_CLASSES = 60
