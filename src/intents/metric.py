"""Métrica oficial de la competición: Categorization Accuracy (fracción de intents acertados)."""
import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true e y_pred deben tener la misma longitud")
    return float((y_true == y_pred).mean())


def fold_scores(y: np.ndarray, proba: np.ndarray, fold: np.ndarray) -> list[float]:
    return [accuracy(y[fold == k], proba[fold == k].argmax(1)) for k in np.unique(fold)]
