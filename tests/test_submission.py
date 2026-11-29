import pandas as pd

from intenciones.submission import validate_submission

TEST = pd.DataFrame({"id": [10, 11, 12], "texto": ["a", "b", "c"]})
CLASSES = ["alarm_set", "weather_query"]


def test_valido():
    sub = pd.DataFrame({"id": [12, 10, 11], "intent": ["alarm_set"] * 3})   # el orden no importa
    assert validate_submission(sub, TEST, CLASSES) == []


def test_ids_que_faltan_o_sobran():
    sub = pd.DataFrame({"id": [10, 11, 13], "intent": ["alarm_set"] * 3})
    assert validate_submission(sub, TEST, CLASSES)


def test_ids_repetidos():
    sub = pd.DataFrame({"id": [10, 10, 11], "intent": ["alarm_set"] * 3})
    assert validate_submission(sub, TEST, CLASSES)


def test_clase_inventada():
    sub = pd.DataFrame({"id": [10, 11, 12], "intent": ["alarm_set", "pizza_order", "alarm_set"]})
    assert validate_submission(sub, TEST, CLASSES)


def test_columnas():
    sub = pd.DataFrame({"Id": [10, 11, 12], "label": ["alarm_set"] * 3})
    assert validate_submission(sub, TEST, CLASSES)
