from types import SimpleNamespace

import numpy as np

from app.services.detection.onnx_detector import OnnxPlateDetector

IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)


def found(x1, y1, x2, y2, confidence):
    return SimpleNamespace(
        bounding_box=SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2),
        confidence=confidence,
    )


def make_detector(*results):
    model = SimpleNamespace(predict=lambda image: list(results))
    return OnnxPlateDetector("unused", 0.4, model=model)


def test_returns_most_confident_plate():
    detector = make_detector(found(0, 0, 50, 20, 0.5), found(60, 10, 120, 40, 0.9))

    detection = detector.detect(IMAGE)

    assert detection.confidence == 0.9
    assert detection.bounding_box.to_xyxy() == (60, 10, 120, 40)


def test_returns_none_when_nothing_found():
    assert make_detector().detect(IMAGE) is None


def test_clips_box_to_image():
    detection = make_detector(found(-5, -3, 250, 40, 0.9)).detect(IMAGE)

    assert detection.bounding_box.to_xyxy() == (0, 0, 200, 40)


def test_ignores_box_outside_image():
    assert make_detector(found(210, 10, 250, 40, 0.9)).detect(IMAGE) is None
