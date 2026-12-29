from app.services.detection.detector import (
    BoundingBox,
    DetectionResult,
    PlateDetector,
)
from app.services.detection.onnx_detector import OnnxPlateDetector

__all__ = [
    "BoundingBox",
    "DetectionResult",
    "OnnxPlateDetector",
    "PlateDetector",
]
