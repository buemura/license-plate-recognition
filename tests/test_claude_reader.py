import base64
import json

import anthropic
import cv2
import httpx2
import numpy as np
import pytest

from app.core.config import Settings
from app.services.ocr.claude_reader import ClaudePlateReader, create_claude_reader

CROP = np.zeros((20, 60, 3), dtype=np.uint8)


def reader_with(handler):
    """A reader using the real SDK, with the network replaced by the handler."""
    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return ClaudePlateReader("claude-sonnet-5-6", client=client)


def reply(text, stop_reason="end_turn"):
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 300, "output_tokens": 20},
        },
    )


def test_returns_the_plate():
    reader = reader_with(lambda request: reply('{"plate": "CDV2172"}'))

    assert reader.read(CROP) == "CDV2172"


def test_removes_separators():
    reader = reader_with(lambda request: reply('{"plate": "cdv-2172"}'))

    assert reader.read(CROP) == "CDV2172"


def test_sends_only_the_crop_to_the_chosen_model():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply('{"plate": null}')

    reader_with(handler).read(CROP)

    body = bodies[0]
    assert body["model"] == "claude-sonnet-5-6"
    assert body["output_config"]["effort"] == "low"
    assert body["fallbacks"] == "default"
    assert "metadata" not in body
    [message] = body["messages"]
    image, prompt = message["content"]
    assert prompt["type"] == "text"
    png = np.frombuffer(base64.b64decode(image["source"]["data"]), dtype=np.uint8)
    assert np.array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), CROP)


@pytest.mark.parametrize(
    "response",
    [
        reply('{"plate": null}'),
        reply('{"plate": ""}'),
        reply('{"plate": "I cannot read this plate"}'),
        reply('{"plate": "CDV2172"}', stop_reason="refusal"),
        reply(None, stop_reason="refusal"),
        reply('{"plate": "CD', stop_reason="max_tokens"),
        reply("not json", stop_reason="schema_enforcement_failed"),
        httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}),
        httpx2.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "down"}}),
    ],
    ids=["unreadable", "empty", "sentence", "refusal", "empty-refusal", "cut-off", "schema", "bad-key", "server-error"],
)
def test_no_usable_answer_returns_none(response):
    assert reader_with(lambda request: response).read(CROP) is None


def test_timeout_returns_none():
    def handler(request):
        raise httpx2.ReadTimeout("slow", request=request)

    assert reader_with(handler).read(CROP) is None


def test_missing_credentials_return_none(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    # Fail instead of reaching the network if credentials are found anyway
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")

    assert ClaudePlateReader("claude-sonnet-5-6").read(CROP) is None


def test_disabled_by_default():
    assert create_claude_reader(Settings(_env_file=None)) is None


def test_enabled_reader_uses_sonnet_and_the_key_from_the_settings():
    settings = Settings(
        _env_file=None, claude_fallback_enabled=True, anthropic_api_key="from-env-file"
    )

    reader = create_claude_reader(settings)

    assert reader.model == "claude-sonnet-5-6"
    assert reader.client.api_key == "from-env-file"
    assert reader.client.timeout == 20
    assert reader.client.max_retries == 1
