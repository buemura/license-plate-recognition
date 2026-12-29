from app.services.ocr.engine import CharacterResult, OCREngine, OCRResult
from app.services.ocr.easyocr_engine import EasyOCREngine
from app.services.ocr.plate_ocr_engine import PlateOCREngine

__all__ = [
    "CharacterResult",
    "OCREngine",
    "OCRResult",
    "EasyOCREngine",
    "PlateOCREngine",
]
