from types import SimpleNamespace

import numpy as np

from app.services.ocr.plate_ocr_engine import PlateOCREngine

IMAGE = np.zeros((20, 60, 3), dtype=np.uint8)


def prediction(text, confidence):
    return SimpleNamespace(text=text, confidence=confidence, region="Brazil")


def read(prediction):
    model = SimpleNamespace(predict=lambda image: prediction)
    return PlateOCREngine("unused", model=model).extract_text(IMAGE)


def test_confidence_is_the_least_certain_character():
    result = read(prediction("ABC", [0.99, 0.6, 0.98]))

    assert result.text == "ABC"
    assert result.confidence == 0.6
    assert result.country == "Brazil"
    assert [c.char for c in result.characters] == ["A", "B", "C"]


def test_padding_confidence_is_ignored():
    result = read(prediction("ABC", [0.99, 0.95, 0.98, 0.1, 0.2]))

    assert result.confidence == 0.95
    assert len(result.characters) == 3


def test_empty_text_has_no_confidence():
    result = read(prediction("", [1.0] * 10))

    assert result.text == ""
    assert result.confidence == 0.0


def test_missing_prediction_is_empty():
    assert read(None).text == ""
