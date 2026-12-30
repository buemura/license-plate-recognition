"""License plate recognition: find the plate, read it, decide how far to trust it."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.core.config import Settings, get_settings
from app.services.detection import OnnxPlateDetector, PlateDetector
from app.services.ocr import (
    ClaudePlateReader,
    EasyOCREngine,
    OCREngine,
    PlateOCREngine,
    create_claude_reader,
)
from app.services.validation import PlateValidator

logger = logging.getLogger(__name__)

# The fallbacks misread small plates, so their crop is enlarged to this width
FALLBACK_WIDTH = 600

# How the plate OCR names the country of each region
COUNTRY_NAMES = {"BR": "Brazil"}


@dataclass
class RecognitionResult:
    """Outcome of one image. No plate number means that recognition failed."""

    plate_number: str | None
    confidence_score: float
    detection_confidence: float
    ocr_confidence: float
    bounding_box: dict | None
    plate_region: str | None
    needs_review: bool


class RecognitionService:
    """Runs the recognition pipeline."""

    def __init__(
        self,
        detector: PlateDetector,
        plate_ocr: OCREngine,
        fallback_ocr: OCREngine,
        validator: PlateValidator | None = None,
        accept_confidence: float = 0.9,
        readable_confidence: float = 0.5,
        fallback_min_confidence: float = 0.3,
        region: str = "BR",
        claude_reader: ClaudePlateReader | None = None,
    ):
        self.detector = detector
        self.plate_ocr = plate_ocr
        self.fallback_ocr = fallback_ocr
        self.validator = validator or PlateValidator()
        self.accept_confidence = accept_confidence
        self.readable_confidence = readable_confidence
        self.fallback_min_confidence = fallback_min_confidence
        self.region = region
        self.claude_reader = claude_reader

    def process_image(self, image_path: str | Path) -> RecognitionResult:
        """Recognize the plate in an image file."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.process_image_array(image)

    def process_image_array(self, image: np.ndarray) -> RecognitionResult:
        """Recognize the plate in a BGR image."""
        detection = self.detector.detect(image)
        if detection:
            crop = self.detector.crop_plate(image, detection, padding=0)
            detection_confidence = detection.confidence
            bounding_box = detection.bounding_box.to_dict()
        else:
            # The user may have cropped the photo to the plate already
            crop = image
            detection_confidence = 0.0
            bounding_box = None

        plate, confidence, region, needs_review = self._read_plate(
            crop, detected=detection is not None
        )
        return RecognitionResult(
            plate_number=plate,
            confidence_score=confidence,
            detection_confidence=detection_confidence,
            ocr_confidence=confidence,
            bounding_box=bounding_box,
            plate_region=region,
            needs_review=needs_review,
        )

    def _read_plate(
        self, crop: np.ndarray, detected: bool
    ) -> tuple[str | None, float, str | None, bool]:
        """Read a cropped plate.

        Returns:
            Tuple of (plate, confidence, region, needs review)
        """
        reading = self.plate_ocr.extract_text(crop)
        logger.info(
            f"Plate OCR: {reading.text!r}, confidence={reading.confidence:.2f}, "
            f"country={reading.country}"
        )
        if not reading.text:
            return None, 0.0, None, False

        validation = self.validator.validate(reading.text, region=self.region)
        # Check the country too: some foreign plates fit a Brazilian format
        is_local = (
            validation.is_exact and reading.country == COUNTRY_NAMES.get(self.region)
        )
        region = self.region if is_local else None

        if reading.confidence >= self.accept_confidence:
            # The only way to skip review: sure of every character, and a local plate
            return reading.text, reading.confidence, region, not is_local

        enlarged = self._enlarge(crop)
        fallback = self._read_with_fallback(enlarged)
        if fallback:
            plate, confidence = fallback
            return plate, confidence, self.region, True

        # Without a detected plate the crop is the whole photo, which is never sent
        if self.claude_reader and detected:
            plate = self.claude_reader.read(enlarged)
            if plate:
                is_exact = self.validator.validate(plate, region=self.region).is_exact
                region = self.region if is_exact else None
                return plate, reading.confidence, region, True

        if reading.confidence >= self.readable_confidence:
            return reading.text, reading.confidence, region, True

        return None, reading.confidence, None, False

    @staticmethod
    def _enlarge(crop: np.ndarray) -> np.ndarray:
        scale = FALLBACK_WIDTH / crop.shape[1]
        return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def _read_with_fallback(self, crop: np.ndarray) -> tuple[str, float] | None:
        """Read the plate with EasyOCR, accepting only a valid plate format."""
        reading = self.fallback_ocr.extract_text(crop)
        logger.info(f"Fallback OCR: {[(r[1], r[2]) for r in reading.raw_results]}")

        # Candidates come sorted by confidence. Each one is checked separately,
        # because joining them creates plates that aren't there.
        for text, confidence in self.fallback_ocr.get_candidates(
            reading, min_confidence=self.fallback_min_confidence
        ):
            validation = self.validator.validate(text, region=self.region)
            if validation.is_valid:
                return validation.text, float(confidence)
        return None


def create_recognition_service(settings: Settings) -> RecognitionService:
    """Create the recognition service, loading the plate models."""
    return RecognitionService(
        detector=OnnxPlateDetector(
            settings.plate_detector_model, settings.plate_detector_confidence
        ),
        plate_ocr=PlateOCREngine(settings.plate_ocr_model),
        fallback_ocr=EasyOCREngine(
            gpu=settings.ocr_gpu, min_confidence=settings.ocr_min_confidence
        ),
        accept_confidence=settings.ocr_accept_confidence,
        readable_confidence=settings.ocr_readable_confidence,
        fallback_min_confidence=settings.ocr_min_confidence,
        region=settings.default_plate_region,
        claude_reader=create_claude_reader(settings),
    )


@lru_cache
def get_recognition_service() -> RecognitionService:
    """Get the recognition service, loading the models on the first call."""
    return create_recognition_service(get_settings())
