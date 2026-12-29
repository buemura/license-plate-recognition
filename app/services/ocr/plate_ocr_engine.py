"""License plate OCR using the fast-alpr ONNX model."""

import numpy as np

from app.services.ocr.engine import CharacterResult, OCREngine, OCRResult


class PlateOCREngine(OCREngine):
    """Reads a cropped plate, with a confidence for each character."""

    def __init__(self, model_name: str, model=None):
        """Load the model. Pass `model` to replace it in tests."""
        if model is None:
            from fast_alpr.default_ocr import DefaultOCR

            # CPU only, so results are the same on macOS and Linux
            model = DefaultOCR(
                hub_ocr_model=model_name, providers=["CPUExecutionProvider"]
            )
        self._model = model

    def extract_text(self, image: np.ndarray) -> OCRResult:
        """Read the plate. The result's confidence is its least certain character."""
        prediction = self._model.predict(image)

        # Check the text first: an empty reading can have a confidence of 1.0
        if prediction is None or not prediction.text:
            return OCRResult(text="", confidence=0.0)

        # The model always returns 10 confidences. The ones after the text are padding.
        characters = [
            CharacterResult(char=char, confidence=float(confidence), position=i)
            for i, (char, confidence) in enumerate(
                zip(prediction.text, prediction.confidence)
            )
        ]
        return OCRResult(
            text=prediction.text,
            confidence=min(c.confidence for c in characters),
            characters=characters,
            country=prediction.region,
        )
