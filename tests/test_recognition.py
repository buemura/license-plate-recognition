import numpy as np
import pytest

from app.services.detection import BoundingBox, DetectionResult, PlateDetector
from app.services.ocr import EasyOCREngine, OCREngine, OCRResult
from app.services.recognition import RecognitionService

IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)
BOX = BoundingBox(x=20, y=30, width=60, height=20)


class FakeDetector(PlateDetector):
    def __init__(self, found=True):
        self.found = found

    def detect(self, image):
        return DetectionResult(BOX, confidence=0.8) if self.found else None

    def detect_all(self, image):
        return [self.detect(image)] if self.found else []


class FakeOCR(OCREngine):
    """Returns the given (text, confidence) segments and records the images it gets."""

    def __init__(self, *segments, country="Brazil"):
        self.segments = segments
        self.country = country
        self.images = []

    def extract_text(self, image):
        self.images.append(image)
        if not self.segments:
            return OCRResult(text="", confidence=0.0)
        text, confidence = self.segments[0]
        return OCRResult(
            text=text,
            confidence=confidence,
            country=self.country,
            raw_results=[(None, t, c) for t, c in self.segments],
        )


class FakeClaude:
    """Returns the given plate and records the images it gets."""

    def __init__(self, plate):
        self.plate = plate
        self.images = []

    def read(self, image):
        self.images.append(image)
        return self.plate


def recognize(plate_ocr, fallback=None, found=True, claude=None):
    service = RecognitionService(
        FakeDetector(found), plate_ocr, fallback or FakeOCR(), claude_reader=claude
    )
    return service.process_image_array(IMAGE)


def test_rule_1_no_text_fails_without_fallback():
    fallback = FakeOCR(("ABC1D23", 0.99))

    result = recognize(FakeOCR(), fallback)

    assert result.plate_number is None
    assert result.needs_review is False
    assert fallback.images == []


@pytest.mark.parametrize("plate", ["ABC1D23", "ABC1234"])
def test_rule_2_sure_and_exact_format_is_completed(plate):
    result = recognize(FakeOCR((plate, 0.9)))

    assert result.plate_number == plate
    assert result.needs_review is False
    assert result.plate_region == "BR"


def test_rule_3_other_format_is_reviewed_without_corrections():
    # The validator could turn the L into a 1, which must never happen here
    result = recognize(FakeOCR(("ABCLD23", 0.99)))

    assert result.plate_number == "ABCLD23"
    assert result.needs_review is True
    assert result.plate_region is None


def test_rule_3_foreign_plate_in_a_brazilian_format_is_reviewed():
    result = recognize(FakeOCR(("INR8137", 0.99), country="Germany"))

    assert result.plate_number == "INR8137"
    assert result.needs_review is True
    assert result.plate_region is None


def test_rule_4_unsure_uses_fallback_with_corrections_and_is_reviewed():
    fallback = FakeOCR(("BRASIL", 1.0), ("BR", 1.0), ("R102A19", 0.61))

    result = recognize(FakeOCR(("31022119", 0.89)), fallback)

    assert result.plate_number == "RIO2A19"
    assert result.confidence_score == 0.61
    assert result.plate_region == "BR"
    assert result.needs_review is True


def test_fallback_gets_the_enlarged_plate_crop():
    fallback = FakeOCR()

    recognize(FakeOCR(("ABC1D23", 0.6)), fallback)

    assert fallback.images[0].shape == (200, 600, 3)


def test_fallback_never_joins_segments():
    fallback = FakeOCR(("BR", 0.99), ("POX4G2", 0.4))

    result = recognize(FakeOCR(("POX4G2", 0.2)), fallback)

    assert result.plate_number is None


def test_rule_5_unsure_but_readable_is_reviewed():
    result = recognize(FakeOCR(("DGXG074", 0.5)))

    assert result.plate_number == "DGXG074"
    assert result.needs_review is True


def test_rule_6_unreadable_fails():
    result = recognize(FakeOCR(("DGXG074", 0.49)))

    assert result.plate_number is None
    assert result.needs_review is False


def test_uses_the_plate_crop_and_reports_its_box():
    plate_ocr = FakeOCR(("ABC1D23", 0.99))

    result = recognize(plate_ocr)

    assert plate_ocr.images[0].shape == (20, 60, 3)
    assert result.bounding_box == {"x": 20, "y": 30, "width": 60, "height": 20}
    assert result.detection_confidence == 0.8


def test_uses_the_full_image_when_no_plate_is_found():
    plate_ocr = FakeOCR(("ABC1D23", 0.99))

    result = recognize(plate_ocr, found=False)

    assert plate_ocr.images[0].shape == IMAGE.shape
    assert result.plate_number == "ABC1D23"
    assert result.bounding_box is None
    assert result.detection_confidence == 0.0


def test_easyocr_failure_falls_through_to_the_plate_ocr_text():
    class BrokenReader:
        def readtext(self, *args, **kwargs):
            raise RuntimeError("broken")

    easyocr = EasyOCREngine()
    easyocr._reader = BrokenReader()

    result = recognize(FakeOCR(("ABC1D23", 0.6)), easyocr)

    assert result.plate_number == "ABC1D23"
    assert result.needs_review is True


def test_claude_reads_what_easyocr_cannot_and_is_always_reviewed():
    claude = FakeClaude("CDV2172")

    result = recognize(FakeOCR(("N211", 0.2)), claude=claude)

    assert result.plate_number == "CDV2172"
    assert result.confidence_score == 0.2  # Claude reports no confidence of its own
    assert result.plate_region == "BR"
    assert result.needs_review is True
    assert claude.images[0].shape == (200, 600, 3)


def test_claude_reading_in_another_format_has_no_region():
    result = recognize(FakeOCR(("N211", 0.2)), claude=FakeClaude("AB12CDE"))

    assert result.plate_number == "AB12CDE"
    assert result.plate_region is None
    assert result.needs_review is True


@pytest.mark.parametrize(
    ("plate_ocr", "fallback", "found"),
    [
        (FakeOCR(("ABC1D23", 0.99)), None, True),
        (FakeOCR(("ABC1D23", 0.6)), FakeOCR(("ABC1D28", 0.8)), True),
        (FakeOCR(("N211", 0.2)), None, False),
    ],
    ids=["plate-ocr-is-sure", "easyocr-found-a-plate", "no-plate-detected"],
)
def test_claude_is_not_called(plate_ocr, fallback, found):
    claude = FakeClaude("CDV2172")

    recognize(plate_ocr, fallback, found, claude)

    assert claude.images == []


@pytest.mark.parametrize(
    ("confidence", "plate"), [(0.6, "DGXG074"), (0.2, None)], ids=["readable", "failed"]
)
def test_without_a_claude_reading_the_plate_ocr_decides(confidence, plate):
    result = recognize(FakeOCR(("DGXG074", confidence)), claude=FakeClaude(None))

    assert result.plate_number == plate
    assert result.needs_review is (plate is not None)
