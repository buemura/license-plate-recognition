# Plate Recognition Improvement: Design

Status: approved, then corrected while planning (country check, see Decision rules)
Date: 2026-12-29

## Goal

Never mark a wrong plate as `COMPLETED`, and read more plates correctly.

On the 7 images in `testdata/`, the current code reads 3 correctly and saves 3 wrong plates as `COMPLETED`.

## Why it fails today

1. **The detector finds cars, not plates.** `yolov8n.pt` is a general model, so EasyOCR reads the whole car, often with the plate at a small size.
2. **Corrections hide mistakes.** The OCR read the `4` in `POX4G21` as `L`. The validator turned it into `1` to fit the format, and the result looked valid.
3. **The score mixes unrelated values.** Detection, OCR and format scores are averaged, so a confident car detection or the word "BRASIL" can lift a bad plate reading. On `testdata/`, a wrong result (0.78) scores higher than a correct one (0.76), so no threshold can separate them.

## Evidence for the new models

`fast-alpr` 0.4.0 combines a plate detector and a plate OCR, both as ONNX models. "Lowest character" is the OCR confidence of the least certain character.

| Image | Actual plate | `fast-alpr` | Lowest character | EasyOCR on the enlarged detector crop |
| --- | --- | --- | --- | --- |
| `plate1` | RIO2A19 | wrong | 0.19 | R102A19 (corrects to RIO2A19) |
| `plate2` | ALJ2669 | ALJ2669 | 1.00 | ALJ2669 |
| `plate3` | INR8137 (German) | INR8137 | 1.00 | INR8137 |
| `plate4` | POX4G21 | POX4G21 | 1.00 | POXGG21 |
| `plate5` | BEE4R22 | BEE4R22 | 0.99 or higher | BEEGR221 |
| `plate6` | FUN0972 | FUN0972 | 0.99 or higher | FUN0972 |
| `plate7` | unreadable | DGXG074 | 0.56 | 667 |

Also checked:

- It installs with the pinned `numpy` 1.26.4 and `opencv-python-headless` 4.10.0.84, and gives the same plates on CPU on macOS and Linux.
- On tight plate crops, the detector missed 2 of 7, but running the OCR directly on the crop still read `plate2` to `plate6` correctly.
- On 7 image areas without a plate, the OCR returned empty text every time.

Seven images support the choice of model. They are too few to state an accuracy rate or to tune thresholds precisely.

## Pipeline

```
image
  │
  ▼
plate detector ── nothing found ──▶ use the full image as the crop
  │ plate box                                    │
  ▼                                              │
plate OCR ◀──────────────────────────────────────┘
  │
  ├─ sure of every character ──▶ decision
  │
  └─ unsure ──▶ EasyOCR on the enlarged crop ──▶ decision
```

If the detector finds several plates, the one with the highest detection confidence is used, as today.

Using the full image when nothing is found covers photos that the user already cropped in the web app.

### Decision rules

The first matching row applies. "Accept" and "readable" are the two thresholds under Settings.

| # | Situation | Plate | Status |
| --- | --- | --- | --- |
| 1 | Plate OCR returned no text | none | `FAILED` |
| 2 | Every character ≥ accept, the text matches a Brazilian format exactly, and the OCR reports Brazil as the country | OCR text | `COMPLETED` |
| 3 | Every character ≥ accept, but the format or the country doesn't match | OCR text | `NEEDS_REVIEW` |
| 4 | Some character < accept, and EasyOCR gives a valid Brazilian plate, with corrections allowed | EasyOCR text | `NEEDS_REVIEW` |
| 5 | Some character < accept, and every character ≥ readable | OCR text | `NEEDS_REVIEW` |
| 6 | Anything else | none | `FAILED` |

- `COMPLETED` has only one path, rule 2. It never includes a corrected character or an EasyOCR result.
- Non-Brazilian plates keep their real text and go to review through rule 3. The format alone can't detect them: the German `INR8137` also fits the old Brazilian format (`ABC1234`). The OCR model reports a country, which was Germany for `plate3` and Brazil for `plate2`, `plate4`, `plate5` and `plate6`.
- `plate7` changes from `FAILED` to `NEEDS_REVIEW` with a wrong suggestion, through rule 5. A reviewer sees it, but it is never accepted automatically.

In rule 4, each EasyOCR segment is validated separately, ignoring words such as "BRASIL" and "BR". The current step that slides a 7-character window over joined text is removed, because it creates plates that aren't there (`BRP0X46` from "BR" and "POX4G21").

### Stored values

The columns and API fields stay the same, but some meanings change:

| Field | New meaning |
| --- | --- |
| `detection_confidence` | Plate detector score, or 0 when the full image was used |
| `ocr_confidence` | Lowest character confidence, or the EasyOCR segment confidence in rule 4 |
| `confidence_score` | Same as `ocr_confidence`; the weighted average is removed |
| `bounding_box` | The plate, not the car; null when the full image was used |
| `plate_region` | `BR` when the plate OCR text matches rule 2's format and country, or in rule 4; otherwise null |
| `needs_review` | True only when the status is `NEEDS_REVIEW` |

Existing rows are not recalculated.

## Code changes

| File | Change |
| --- | --- |
| `app/services/detection/onnx_detector.py` | New: wraps the `fast-alpr` detector in the `PlateDetector` interface |
| `app/services/ocr/plate_ocr_engine.py` | New: wraps the `fast-alpr` OCR in the `OCREngine` interface, with a confidence for each character |
| `app/services/ocr/engine.py` | `OCRResult` gets an optional country |
| `app/services/recognition.py` | Rewritten around the pipeline and decision rules above |
| `app/services/validation/validator.py` | Report whether text matched exactly or needed corrections; the format rules stay |
| `app/worker/tasks.py` | Load the models once per worker process instead of on every task |
| `app/core/config.py`, `.env.example` | New settings, listed below |
| `pyproject.toml`, `uv.lock` | Add `fast-alpr[onnx]==0.4.0` and `pytest` (dev); remove `ultralytics` |
| `Dockerfile` | Download the ONNX models at build time; stop copying `yolov8n.pt` |
| `yolov8n.pt`, `yolo_detector.py`, `app/services/preprocessing/` | Deleted: nothing would use them |

The OCR adapter must drop padding positions, because the model returns 10 confidences even for a 7-character plate. Empty text can come with a confidence of 1.0, so text is always checked before confidence.

The API routes, database schema and web app don't change. `torch` stays, because EasyOCR needs it.

### Settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `PLATE_DETECTOR_MODEL` | `yolo-v9-t-384-license-plate-end2end` | Detector model |
| `PLATE_DETECTOR_CONFIDENCE` | `0.4` | Minimum detection score |
| `PLATE_OCR_MODEL` | `cct-xs-v2-global-model` | OCR model |
| `OCR_ACCEPT_CONFIDENCE` | `0.9` | "Accept" threshold |
| `OCR_READABLE_CONFIDENCE` | `0.5` | "Readable" threshold |

`OCR_GPU`, `OCR_MIN_CONFIDENCE` and `DEFAULT_PLATE_REGION` stay. The first two apply only to EasyOCR.

These are removed: `USE_PLATE_DETECTION`, `PLATE_DETECTION_MODEL`, `PLATE_DETECTION_CONFIDENCE`, `NEEDS_REVIEW_THRESHOLD`, `AUTO_ACCEPT_THRESHOLD`, `ENABLE_ENHANCED_RETRY` and `MAX_PROCESSING_ATTEMPTS`.

The settings class currently rejects unknown entries in `.env`, so an existing `.env` would stop the app from starting. It will be changed to ignore them.

### Errors

- **A model can't be loaded:** the task fails with a clear error and uses the existing retry. It does not silently switch to another detector.
- **EasyOCR fails:** log it and continue with rules 5 and 6.
- **The image can't be read:** same as today.

## Testing

**Unit tests** (`tests/`, run with `make test`) use fake detector and OCR objects, so they need no models. They cover each decision rule, padding and empty text, the full-image path, an EasyOCR failure, and an old `.env` with removed settings.

**Benchmark** (`make benchmark`) runs the real models on `testdata/` without the database or queue. `testdata/expected.json` holds the correct plate for each image, or null when it is unreadable. It prints a result per image and these totals:

- correct and `COMPLETED`
- wrong and `COMPLETED` (the command fails if this is above 0)
- sent to review, with how many had the right text
- `FAILED`

New photos only need the image file and one line in `expected.json`.

## Done when

1. `plate2`, `plate4`, `plate5` and `plate6` are `COMPLETED` with the correct plate.
2. `plate1` and `plate3` are `NEEDS_REVIEW` with the correct plate.
3. `plate7` is not `COMPLETED`.
4. The benchmark gives the same plates and statuses on macOS and in the Docker image.
5. Unit tests pass, and an upload works end to end both locally and with `make docker-up-full`.

## Order of work

1. Benchmark and expected plates, with the current code as the baseline
2. Detector and OCR adapters
3. Decision rules with unit tests
4. Settings, worker and Docker
5. Removal of the old code, and README updates

## Risks

- **Small project:** `fast-alpr` has a smaller community than EasyOCR. The version is pinned, and the interfaces keep it replaceable.
- **Confident mistakes:** the OCR could be sure and wrong on photos unlike these. More real photos in the benchmark are the best protection.
- **Model downloads:** models come from the internet on the first local run and during the Docker build. Running containers won't need to download them.

## Not included

- Two-line motorcycle plates: there are no samples to test with
- Several plates in one photo
- Accepting non-Brazilian formats automatically
- Training or fine-tuning a model
- Removing EasyOCR and `torch`: possible later if the benchmark shows the fallback isn't needed
