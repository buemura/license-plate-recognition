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
