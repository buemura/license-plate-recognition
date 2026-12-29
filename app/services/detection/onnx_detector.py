"""License plate detector using the fast-alpr ONNX model."""

import numpy as np

from app.services.detection.detector import (
    BoundingBox,
    DetectionResult,
    PlateDetector,
)


class OnnxPlateDetector(PlateDetector):
    """Finds license plates, not whole vehicles."""

    def __init__(self, model_name: str, confidence_threshold: float, model=None):
        """Load the model. Pass `model` to replace it in tests."""
        if model is None:
            from fast_alpr.default_detector import DefaultDetector

            # CPU only, so results are the same on macOS and Linux
            model = DefaultDetector(
                model_name=model_name,
                conf_thresh=confidence_threshold,
                providers=["CPUExecutionProvider"],
            )
        self._model = model

    def detect(self, image: np.ndarray) -> DetectionResult | None:
        """Detect the most confident license plate in the image."""
        detections = self.detect_all(image)
        return detections[0] if detections else None

    def detect_all(self, image: np.ndarray) -> list[DetectionResult]:
        """Detect all license plates in the image, most confident first."""
        height, width = image.shape[:2]
        detections = []

        for found in self._model.predict(image):
            box = found.bounding_box
            # The model can place a box partly outside the image
            x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
            x2, y2 = min(width, int(box.x2)), min(height, int(box.y2))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                DetectionResult(
                    bounding_box=BoundingBox.from_xyxy(x1, y1, x2, y2),
                    confidence=float(found.confidence),
                )
            )

        return sorted(detections, key=lambda d: d.confidence, reverse=True)
