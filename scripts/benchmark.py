"""Run the real recognition models on testdata/ and compare with the known plates.

Fails if any wrong plate would be saved as COMPLETED.
With --claude, difficult plates also go to the paid Anthropic API.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from app.core.config import Settings, get_settings
from app.services.recognition import create_recognition_service

TESTDATA = Path("testdata")


def classify(expected: str | None, plate: str | None, needs_review: bool) -> str:
    """Name the outcome of one image."""
    if not plate:
        return "failed"
    correct = plate == expected
    if needs_review:
        return "review, right text" if correct else "review, wrong text"
    return "completed, correct" if correct else "completed, WRONG"


def benchmark_settings(use_claude: bool) -> Settings:
    """The app's settings, using the paid API only if the caller asks for it."""
    return get_settings().model_copy(update={"claude_fallback_enabled": use_claude})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claude", action="store_true", help="use the paid API")
    use_claude = parser.parse_args().claude
    if use_claude:
        # Show each answer with its token use, which gives the cost
        logging.basicConfig()
        logging.getLogger("app.services.ocr.claude_reader").setLevel(logging.INFO)

    expected_plates = json.loads((TESTDATA / "expected.json").read_text())
    service = create_recognition_service(benchmark_settings(use_claude))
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
