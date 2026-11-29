import numpy as np
import pytest

from intenciones.metric import accuracy, fold_scores


def test_accuracy_a_mano():
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "x", "d"]) == 0.75


def test_longitudes_distintas():
    with pytest.raises(ValueError):
        accuracy([1, 2], [1])


def test_fold_scores():
    y = np.array([0, 1, 0, 1])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
    assert fold_scores(y, p, np.array([0, 0, 1, 1])) == [1.0, 0.5]
