import pytest

from scripts.benchmark import benchmark_settings, classify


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


@pytest.mark.parametrize("use_claude", [True, False])
def test_only_the_claude_option_decides_if_the_paid_api_is_used(monkeypatch, use_claude):
    monkeypatch.setenv("CLAUDE_FALLBACK_ENABLED", str(not use_claude))

    assert benchmark_settings(use_claude).claude_fallback_enabled is use_claude
