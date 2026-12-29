# Plate Recognition Improvement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop saving wrong plates as `COMPLETED`, and read more plates correctly, by using models trained on license plates and strict acceptance rules.

**Architecture:** A plate detector crops the plate and a plate OCR reads it with a confidence for each character. `RecognitionService` accepts a result only when every character is certain and the plate is Brazilian. Otherwise it asks EasyOCR or sends the result to review. The models sit behind the existing `PlateDetector` and `OCREngine` interfaces.

**Tech Stack:** Python 3.12, fast-alpr 0.4.0 (ONNX Runtime), EasyOCR 1.7.2, OpenCV, Celery, pytest, uv, Docker

**Spec:** `docs/superpowers/specs/2026-12-29-plate-recognition-design.md`

All code below was run in a scratch copy of the repo at commit `b67d382`, on macOS and in the Linux image. The expected outputs are the real ones, except in Task 5, which still has to be run.

## Global Constraints

- `COMPLETED` needs all of these: every character ≥ 0.9, an exact Brazilian format, and Brazil as the country reported by the OCR. Corrected characters and EasyOCR results always go to review.
- Keep the pins `numpy==1.26.4`, `opencv-python-headless==4.10.0.84` and `easyocr==1.7.2`. Add `fast-alpr[onnx]==0.4.0`.
- Run the ONNX models with `CPUExecutionProvider` only, so macOS and Linux give the same results.
- Don't change the API routes, the database schema or `web/`.
- Run Python through `uv run`, from the repo root.
- Work on a branch, not on `main`.

## Before you start

```bash
git switch -c feat/plate-recognition
git add docs/superpowers
git commit -m "docs: add plate recognition spec and plan" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
uv sync
```

## File overview

| File | Responsibility | Task |
| --- | --- | --- |
| `testdata/expected.json` | Correct plate for each sample image | 1 |
| `scripts/benchmark.py` | Runs the real models and compares with the expected plates | 1 |
| `app/services/detection/onnx_detector.py` | Finds plates | 2 |
| `app/services/ocr/plate_ocr_engine.py` | Reads a plate crop | 2 |
| `app/services/recognition.py` | Pipeline and decision rules | 3 |
| `app/core/config.py` | Settings | 3 |
| `app/worker/tasks.py` | Uses one service per worker process | 3 |
| `Dockerfile` | Bundles the plate models | 4 |

---

### Task 1: Benchmark and baseline

**Files:**
- Create: `testdata/expected.json`, `scripts/benchmark.py`, `tests/test_benchmark.py`
- Modify: `pyproject.toml`, `uv.lock`, `Makefile`

**Interfaces:**
- Consumes: `get_recognition_service().process_image(path)`, which already exists. Task 3 keeps this call working.
- Produces: `classify(expected: str | None, plate: str | None, needs_review: bool) -> str`, `make test` and `make benchmark`

- [ ] **Step 1: Add pytest**

Run: `uv add --dev pytest`

Then add this at the end of `pyproject.toml`:

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 2: Write the failing test** in `tests/test_benchmark.py`

```python
import pytest

from scripts.benchmark import classify


@pytest.mark.parametrize(
    ("expected", "plate", "needs_review", "outcome"),
    [
        ("ABC1D23", "ABC1D23", False, "completed, correct"),
        ("ABC1D23", "ABC1D28", False, "completed, WRONG"),
        ("ABC1D23", "ABC1D23", True, "review, right text"),
        ("ABC1D23", "ABC1D28", True, "review, wrong text"),
        ("ABC1D23", None, False, "failed"),
        (None, "ABC1D23", False, "completed, WRONG"),
    ],
)
def test_classify(expected, plate, needs_review, outcome):
    assert classify(expected, plate, needs_review) == outcome
```

- [ ] **Step 3: Run it and see it fail**

Run: `uv run pytest -q`
Expected: an error, `No module named 'scripts'`

- [ ] **Step 4: Add the expected plates** in `testdata/expected.json`

`plate7.jpg` is too small to read, so its value is `null`.

```json
{
  "plate1.jpg": "RIO2A19",
  "plate2.jpg": "ALJ2669",
  "plate3.jpg": "INR8137",
  "plate4.jpg": "POX4G21",
  "plate5.jpg": "BEE4R22",
  "plate6.jpg": "FUN0972",
  "plate7.jpg": null
}
```

- [ ] **Step 5: Write the benchmark** in `scripts/benchmark.py`

```python
"""Run the real recognition models on testdata/ and compare with the known plates.

Fails if any wrong plate would be saved as COMPLETED.
"""

import json
import sys
from pathlib import Path

from app.services.recognition import get_recognition_service

TESTDATA = Path("testdata")


def classify(expected: str | None, plate: str | None, needs_review: bool) -> str:
    """Name the outcome of one image."""
    if not plate:
        return "failed"
    correct = plate == expected
    if needs_review:
        return "review, right text" if correct else "review, wrong text"
    return "completed, correct" if correct else "completed, WRONG"


def main() -> int:
    expected_plates = json.loads((TESTDATA / "expected.json").read_text())
    service = get_recognition_service()
    outcomes = []

    for name, expected in expected_plates.items():
        result = service.process_image(TESTDATA / name)
        outcome = classify(expected, result.plate_number, result.needs_review)
        outcomes.append(outcome)
        print(
            f"{name:12} expected={expected or '-':8} got={result.plate_number or '-':8} "
            f"confidence={result.confidence_score:.2f}  {outcome}"
        )

    print()
    for outcome in sorted(set(outcomes)):
        print(f"{outcome}: {outcomes.count(outcome)} of {len(outcomes)}")

    return 1 if "completed, WRONG" in outcomes else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Add the `make` targets**

In `Makefile`, add `test benchmark` to the end of the `.PHONY` line. Under `Utilities:` in `help`, add:

```make
	@echo "  make test           - Run the unit tests"
	@echo "  make benchmark      - Check recognition against testdata/expected.json"
```

At the end of the file, add:

```make

# Unit tests (no models needed)
test:
	uv run pytest

# Real models on testdata/. Fails if a wrong plate would be COMPLETED
benchmark:
	uv run python -m scripts.benchmark
```

- [ ] **Step 7: Run the tests**

Run: `make test`
Expected: `6 passed`

- [ ] **Step 8: Record the baseline**

Run: `make benchmark` (about 30 seconds)
Expected: it **fails**, because the current code completes 3 wrong plates:

```
completed, WRONG: 3 of 7
completed, correct: 3 of 7
failed: 1 of 7
```

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock Makefile testdata/expected.json scripts tests
git commit -m "test: add a recognition benchmark" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 2: Plate detector and plate OCR

Nothing uses these classes until Task 3, so the app keeps working as before.

**Files:**
- Create: `app/services/detection/onnx_detector.py`, `app/services/ocr/plate_ocr_engine.py`
- Modify: `app/services/ocr/engine.py`, `app/services/detection/__init__.py`, `app/services/ocr/__init__.py`, `pyproject.toml`, `uv.lock`
- Test: `tests/test_onnx_detector.py`, `tests/test_plate_ocr_engine.py`

**Interfaces:**
- Consumes: `PlateDetector`, `DetectionResult`, `BoundingBox`, `OCREngine`, `OCRResult` and `CharacterResult`, which already exist
- Produces:
  - `OnnxPlateDetector(model_name: str, confidence_threshold: float, model=None)`
  - `PlateOCREngine(model_name: str, model=None)`
  - `OCRResult.country: str | None`, for example `"Brazil"`
  - For `PlateOCREngine`, `OCRResult.confidence` is the lowest character confidence

- [ ] **Step 1: Add the dependency**

Run: `uv add 'fast-alpr[onnx]==0.4.0'`

- [ ] **Step 2: Write the failing detector tests** in `tests/test_onnx_detector.py`

```python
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
```

- [ ] **Step 3: Write the failing OCR tests** in `tests/test_plate_ocr_engine.py`

```python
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
```

- [ ] **Step 4: Run them and see them fail**

Run: `make test`
Expected: two collection errors, `No module named 'app.services.detection.onnx_detector'` and `No module named 'app.services.ocr.plate_ocr_engine'`

- [ ] **Step 5: Write the detector** in `app/services/detection/onnx_detector.py`

```python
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
```

- [ ] **Step 6: Write the OCR engine** in `app/services/ocr/plate_ocr_engine.py`

```python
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
```

- [ ] **Step 7: Add the country field and the exports**

```diff
--- a/app/services/detection/__init__.py
+++ b/app/services/detection/__init__.py
@@ -4,4 +4,5 @@ from app.services.detection.detector import (
     PlateDetector,
 )
+from app.services.detection.onnx_detector import OnnxPlateDetector
 from app.services.detection.yolo_detector import YOLOPlateDetector
 
@@ -9,4 +10,5 @@ __all__ = [
     "BoundingBox",
     "DetectionResult",
+    "OnnxPlateDetector",
     "PlateDetector",
     "YOLOPlateDetector",
--- a/app/services/ocr/__init__.py
+++ b/app/services/ocr/__init__.py
@@ -1,4 +1,5 @@
 from app.services.ocr.engine import CharacterResult, OCREngine, OCRResult
 from app.services.ocr.easyocr_engine import EasyOCREngine
+from app.services.ocr.plate_ocr_engine import PlateOCREngine
 
 __all__ = [
@@ -7,3 +8,4 @@ __all__ = [
     "OCRResult",
     "EasyOCREngine",
+    "PlateOCREngine",
 ]
--- a/app/services/ocr/engine.py
+++ b/app/services/ocr/engine.py
@@ -25,4 +25,5 @@ class OCRResult:
     bounding_boxes: list[dict] = field(default_factory=list)
     raw_results: list[tuple] = field(default_factory=list)  # Original OCR output
+    country: str | None = None  # Country of the plate, if the engine reports it
 
 
```

- [ ] **Step 8: Run the tests**

Run: `make test`
Expected: `14 passed`

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock app/services tests
git commit -m "feat: add plate detector and plate OCR models" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 3: Decision rules, settings and worker

These change together, because the worker, the settings and the service depend on each other.

**Files:**
- Modify: `app/services/recognition.py` (replace the whole file), `app/services/validation/validator.py`, `app/core/config.py`, `.env.example`, `app/worker/tasks.py`
- Test: `tests/test_recognition.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `OnnxPlateDetector`, `PlateOCREngine` and `OCRResult.country` from Task 2
- Produces:
  - `RecognitionService(detector, plate_ocr, fallback_ocr, validator=None, accept_confidence=0.9, readable_confidence=0.5, fallback_min_confidence=0.3, region="BR")`
  - `RecognitionService.process_image(path) -> RecognitionResult`
  - `get_recognition_service() -> RecognitionService`, which loads the models once per process
  - `ValidationResult.is_exact: bool`

- [ ] **Step 1: Write the failing rule tests** in `tests/test_recognition.py`

The rule numbers match the table in the spec.

```python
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


def recognize(plate_ocr, fallback=None, found=True):
    service = RecognitionService(FakeDetector(found), plate_ocr, fallback or FakeOCR())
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
```

- [ ] **Step 2: Write the failing settings test** in `tests/test_config.py`

```python
from app.core.config import Settings


def test_env_file_with_removed_settings_still_loads(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("PLATE_DETECTION_MODEL=yolov8n.pt\nOCR_ACCEPT_CONFIDENCE=0.95\n")

    settings = Settings(_env_file=env_file)

    assert settings.ocr_accept_confidence == 0.95
```

- [ ] **Step 3: Run them and see them fail**

Run: `make test`
Expected: the new tests fail, with `Extra inputs are not permitted` in `test_config.py` and errors from the old `RecognitionService` in `test_recognition.py`

- [ ] **Step 4: Report exact matches** in `app/services/validation/validator.py`

```diff
--- a/app/services/validation/validator.py
+++ b/app/services/validation/validator.py
@@ -20,4 +20,9 @@ class ValidationResult:
     is_valid: bool = False  # Whether the result matches a known format
 
+    @property
+    def is_exact(self) -> bool:
+        """Whether the original text matched a format without corrections."""
+        return self.is_valid and not self.corrections_made
+
 
 @dataclass
```

- [ ] **Step 5: Change the settings** in `app/core/config.py` and `.env.example`

```diff
--- a/.env.example
+++ b/.env.example
@@ -23,21 +23,17 @@ SUPABASE_BUCKET=
 CORS_ORIGINS=["http://localhost:5173", "http://localhost:3000"]
 
-# Recognition - Detection
-USE_PLATE_DETECTION=true
-PLATE_DETECTION_MODEL=yolov8n.pt
-PLATE_DETECTION_CONFIDENCE=0.5
+# Recognition - Plate detector
+PLATE_DETECTOR_MODEL=yolo-v9-t-384-license-plate-end2end
+PLATE_DETECTOR_CONFIDENCE=0.4
 
-# Recognition - OCR
+# Recognition - Plate OCR (applies to the least certain character)
+PLATE_OCR_MODEL=cct-xs-v2-global-model
+OCR_ACCEPT_CONFIDENCE=0.9
+OCR_READABLE_CONFIDENCE=0.5
+
+# Recognition - EasyOCR fallback
 OCR_MIN_CONFIDENCE=0.3
 OCR_GPU=false
 
-# Recognition - Confidence thresholds
-NEEDS_REVIEW_THRESHOLD=0.6
-AUTO_ACCEPT_THRESHOLD=0.85
-
-# Recognition - Retry settings
-ENABLE_ENHANCED_RETRY=true
-MAX_PROCESSING_ATTEMPTS=3
-
 # Recognition - Validation
 DEFAULT_PLATE_REGION=BR
--- a/app/core/config.py
+++ b/app/core/config.py
@@ -31,25 +31,26 @@ class Settings(BaseSettings):
     cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
 
-    # Recognition - Detection
-    use_plate_detection: bool = True
-    plate_detection_model: str = "yolov8n.pt"
-    plate_detection_confidence: float = 0.5
+    # Recognition - Plate detector
+    plate_detector_model: str = "yolo-v9-t-384-license-plate-end2end"
+    plate_detector_confidence: float = 0.4
 
-    # Recognition - OCR
+    # Recognition - Plate OCR (applies to the least certain character)
+    plate_ocr_model: str = "cct-xs-v2-global-model"
+    ocr_accept_confidence: float = 0.9
+    ocr_readable_confidence: float = 0.5
+
+    # Recognition - EasyOCR fallback
     ocr_min_confidence: float = 0.3
     ocr_gpu: bool = False
 
-    # Recognition - Confidence thresholds
-    needs_review_threshold: float = 0.6
-    auto_accept_threshold: float = 0.85
-
-    # Recognition - Retry settings
-    enable_enhanced_retry: bool = True
-    max_processing_attempts: int = 3
-
     # Recognition - Validation
     default_plate_region: str = "BR"
 
-    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
+    # Ignore unknown entries, so a .env with removed settings still works
+    model_config = {
+        "env_file": ".env",
+        "env_file_encoding": "utf-8",
+        "extra": "ignore",
+    }
 
 
```

- [ ] **Step 6: Replace all of `app/services/recognition.py`**

```python
"""License plate recognition: find the plate, read it, decide how far to trust it."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.core.config import get_settings
from app.services.detection import OnnxPlateDetector, PlateDetector
from app.services.ocr import EasyOCREngine, OCREngine, PlateOCREngine
from app.services.validation import PlateValidator

logger = logging.getLogger(__name__)

# EasyOCR misreads small plates, so its crop is enlarged to this width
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
    ):
        self.detector = detector
        self.plate_ocr = plate_ocr
        self.fallback_ocr = fallback_ocr
        self.validator = validator or PlateValidator()
        self.accept_confidence = accept_confidence
        self.readable_confidence = readable_confidence
        self.fallback_min_confidence = fallback_min_confidence
        self.region = region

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

        plate, confidence, region, needs_review = self._read_plate(crop)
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
        self, crop: np.ndarray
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

        fallback = self._read_with_fallback(crop)
        if fallback:
            plate, confidence = fallback
            return plate, confidence, self.region, True

        if reading.confidence >= self.readable_confidence:
            return reading.text, reading.confidence, region, True

        return None, reading.confidence, None, False

    def _read_with_fallback(self, crop: np.ndarray) -> tuple[str, float] | None:
        """Read the plate with EasyOCR, accepting only a valid plate format."""
        scale = FALLBACK_WIDTH / crop.shape[1]
        enlarged = cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        reading = self.fallback_ocr.extract_text(enlarged)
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


@lru_cache
def get_recognition_service() -> RecognitionService:
    """Get the recognition service, loading the models on the first call."""
    settings = get_settings()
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
    )
```

- [ ] **Step 7: Use the shared service** in `app/worker/tasks.py`

```diff
--- a/app/worker/tasks.py
+++ b/app/worker/tasks.py
@@ -9,8 +9,5 @@ from sqlalchemy.orm import Session
 
 from app.models import RecognitionRequest, RecognitionStatus
-from app.services.recognition import (
-    RecognitionConfig,
-    RecognitionService,
-)
+from app.services.recognition import get_recognition_service
 from app.core.config import get_settings
 from app.worker.celery_app import celery_app
@@ -32,31 +29,7 @@ SyncSession = sessionmaker(bind=sync_engine)
 
 
-def _create_recognition_service() -> RecognitionService:
-    """Create recognition service with settings from config."""
-    config = RecognitionConfig(
-        use_plate_detection=settings.use_plate_detection,
-        plate_detection_model=settings.plate_detection_model,
-        detection_confidence=settings.plate_detection_confidence,
-        min_ocr_confidence=settings.ocr_min_confidence,
-        ocr_gpu=settings.ocr_gpu,
-        default_region=settings.default_plate_region,
-        needs_review_threshold=settings.needs_review_threshold,
-        auto_accept_threshold=settings.auto_accept_threshold,
-        enable_enhanced_retry=settings.enable_enhanced_retry,
-        max_processing_attempts=settings.max_processing_attempts,
-    )
-    return RecognitionService(config=config)
-
-
 @celery_app.task(bind=True, max_retries=3)
 def process_plate_recognition(self, request_id: str):
-    """Process license plate recognition asynchronously.
-
-    Uses the enhanced recognition pipeline with:
-    - Plate detection (YOLOv8)
-    - Advanced preprocessing
-    - Context-based validation
-    - Confidence scoring
-    """
+    """Process license plate recognition asynchronously."""
     db: Session = SyncSession()
 
@@ -86,7 +59,6 @@ def process_plate_recognition(self, request_id: str):
             raise FileNotFoundError(f"Image not found: {image_path}")
 
-        # Process the image using enhanced pipeline
-        recognition_service = _create_recognition_service()
-        recognition_result = recognition_service.process_image(image_path)
+        # Process the image (models are loaded once per worker process)
+        recognition_result = get_recognition_service().process_image(image_path)
 
         # Update the request with full recognition results
```

- [ ] **Step 8: Run the tests**

Run: `make test`
Expected: `28 passed`

- [ ] **Step 9: Check that the API still imports**

Run: `uv run python -c "import app.main; print('ok')"`
Expected: `ok`

- [ ] **Step 10: Run the benchmark**

Run: `make benchmark`
Expected: it passes. Confidences can vary slightly, but plates and outcomes must match:

```
plate1.jpg   expected=RIO2A19  got=RIO2A19  confidence=0.61  review, right text
plate2.jpg   expected=ALJ2669  got=ALJ2669  confidence=1.00  completed, correct
plate3.jpg   expected=INR8137  got=INR8137  confidence=1.00  review, right text
plate4.jpg   expected=POX4G21  got=POX4G21  confidence=1.00  completed, correct
plate5.jpg   expected=BEE4R22  got=BEE4R22  confidence=1.00  completed, correct
plate6.jpg   expected=FUN0972  got=FUN0972  confidence=1.00  completed, correct
plate7.jpg   expected=-        got=DGXG074  confidence=0.56  review, wrong text
```

- [ ] **Step 11: Commit**

```bash
git add app .env.example tests
git commit -m "feat: only complete plates that were read with certainty" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 4: Remove the old code and bundle the models

**Files:**
- Delete: `yolov8n.pt`, `app/services/detection/yolo_detector.py`, `app/services/preprocessing/`
- Modify: `app/services/detection/__init__.py`, `pyproject.toml`, `uv.lock`, `Dockerfile`, `README.md`

**Interfaces:**
- Consumes: the service from Task 3, which no longer uses any of the deleted code
- Produces: a Docker image that loads the plate models without internet access

- [ ] **Step 1: Delete the old files**

```bash
git rm -r yolov8n.pt app/services/detection/yolo_detector.py app/services/preprocessing
```

- [ ] **Step 2: Remove the old export**

```diff
--- a/app/services/detection/__init__.py
+++ b/app/services/detection/__init__.py
@@ -5,5 +5,4 @@ from app.services.detection.detector import (
 )
 from app.services.detection.onnx_detector import OnnxPlateDetector
-from app.services.detection.yolo_detector import YOLOPlateDetector
 
 __all__ = [
@@ -12,4 +11,3 @@ __all__ = [
     "OnnxPlateDetector",
     "PlateDetector",
-    "YOLOPlateDetector",
 ]
```

- [ ] **Step 3: Remove `ultralytics` and repair OpenCV**

```bash
uv remove ultralytics
uv sync --reinstall-package opencv-python-headless
```

The second command is required. `ultralytics` brought in `opencv-python`, which shares its `cv2` folder with `opencv-python-headless`. Removing it breaks the folder, and code fails with `module 'cv2' has no attribute 'resize'`. Every existing `.venv` needs this once; new ones and Docker don't.

In `pyproject.toml`, change the comment above `fast-alpr` from `# Plate detection` to `# Plate detection and OCR`.

- [ ] **Step 4: Bundle the models** in `Dockerfile`

```diff
--- a/Dockerfile
+++ b/Dockerfile
@@ -26,8 +26,11 @@ COPY pyproject.toml uv.lock ./
 RUN uv sync --locked --no-dev --no-cache
 
+# Download the plate models. The names must match the defaults in app/core/config.py
+RUN python -c "from fast_alpr import ALPR; ALPR(detector_model='yolo-v9-t-384-license-plate-end2end', ocr_model='cct-xs-v2-global-model')"
+
 # Copy application code
 COPY app/ ./app/
 COPY migrations/ ./migrations/
-COPY alembic.ini yolov8n.pt ./
+COPY alembic.ini ./
 
 # Create uploads directory
```

- [ ] **Step 5: Update `README.md`**

Replace the opening paragraph with:

```markdown
Full-stack license plate recognition app. Upload an image in the web UI, the API queues a Celery task, and the worker finds the plate and reads it with models trained on license plates. When a reading is uncertain, EasyOCR gives a second opinion and the result goes to review.
```

Replace the sentence "The first recognition takes longer because the worker downloads the EasyOCR models." with:

```markdown
The first uncertain plate takes longer, because the worker downloads the EasyOCR models.
```

Replace the `NEEDS_REVIEW_THRESHOLD` line with:

```markdown
- `OCR_ACCEPT_CONFIDENCE`: a plate is `COMPLETED` only if every character reaches this confidence and the plate is Brazilian; other readable plates are marked `NEEDS_REVIEW`
```

Add this section before `## Python Dependencies`:

````markdown
## Tests

```bash
make test        # Unit tests
make benchmark   # Real models on testdata/
```

To add a photo to the benchmark, put it in `testdata/` and add its plate to `testdata/expected.json`, or `null` if it can't be read.

If `cv2` errors appear after updating an older checkout, run `uv sync --reinstall-package opencv-python-headless`.
````

- [ ] **Step 6: Check that nothing refers to the old code**

Run: `git grep -nE 'yolov8|ultralytics|preprocessing|NEEDS_REVIEW_THRESHOLD' -- . ':!uv.lock' ':!docs'`
Expected: only the old setting in `tests/test_config.py`

- [ ] **Step 7: Run tests and benchmark**

Run: `make test`, then `make benchmark`
Expected: `28 passed`, and the same benchmark results as in Task 3

- [ ] **Step 8: Build the image and check it on Linux**

```bash
docker build -t lpr-check .
docker run --rm --network none lpr-check python -c "
from app.core.config import get_settings
from app.services.detection import OnnxPlateDetector
from app.services.ocr import PlateOCREngine
s = get_settings()
OnnxPlateDetector(s.plate_detector_model, s.plate_detector_confidence)
PlateOCREngine(s.plate_ocr_model)
print('models load offline')"
docker run --rm -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/testdata:/app/testdata:ro" lpr-check python -m scripts.benchmark
docker rmi lpr-check
```

Expected: `models load offline`, then the same plates and outcomes as on macOS. The confidence of `plate1` was 0.59 on Linux.

- [ ] **Step 9: Commit**

```bash
git add -A app pyproject.toml uv.lock Dockerfile README.md yolov8n.pt
git commit -m "refactor: remove the general YOLO model and unused preprocessing" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

### Task 5: End-to-end check

No code changes are expected. The ports 5432, 6379, 8000, 5173 and 80 must be free. If another project uses them, ask before stopping it.

**Interfaces:**
- Consumes: everything above
- Produces: confirmation of the spec's "Done when" list

- [ ] **Step 1: Check the local flow**

The separate Compose project keeps this away from your own data.

```bash
export COMPOSE_PROJECT_NAME=lpr-e2e
docker compose up -d --wait
make migrate
```

Run `make api` and `make worker` in two more terminals. Then upload the sample that should be completed and the one that should be reviewed:

```bash
for n in 4 1; do
  id=$(curl -s localhost:8000/api/v1/recognition -F "file=@testdata/plate$n.jpg" | python3 -c 'import json,sys; print(json.load(sys.stdin)["request_id"])')
  sleep 30
  curl -s "localhost:8000/api/v1/recognition/$id"; echo
done
```

Expected:
- `plate4`: `"plate_number":"POX4G21"`, `"status":"COMPLETED"`, and a `bounding_box` around the plate (about 425 × 172)
- `plate1`: `"plate_number":"RIO2A19"`, `"status":"NEEDS_REVIEW"`

- [ ] **Step 2: Check that the models load only once**

In the worker output, compare the times of the two tasks.
Expected: the message about ONNX Runtime providers appears once, not once per upload

- [ ] **Step 3: Check the web app**

Run `pnpm dev` in `web/` and open `http://localhost:5173`. Open both requests, then upload a photo cropped to its plate.
Expected: both show the results from Step 1, and the cropped photo is recognized

- [ ] **Step 4: Check the full Docker stack**

Stop `make api`, `make worker` and `pnpm dev` first.

```bash
make docker-up-full
curl -s localhost/api/v1/recognition -F "file=@testdata/plate4.jpg"
```

Open `http://localhost` and check that the request is `COMPLETED` with `POX4G21`.

- [ ] **Step 5: Clean up**

This deletes only the data of the `lpr-e2e` test project.

```bash
docker compose -p lpr-e2e --profile full down -v
unset COMPOSE_PROJECT_NAME
```
