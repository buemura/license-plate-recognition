"""Reads difficult plates with a Claude model, through the paid Anthropic API."""

import base64
import logging
import re

import anthropic
import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.config import Settings

logger = logging.getLogger(__name__)

# Leaves room for the model's thinking, which counts as output
MAX_TOKENS = 4096

PROMPT = """This is a crop of a photo showing a vehicle license plate, probably Brazilian. \
Brazilian plates have 7 characters: ABC1234 (older) or ABC1D23 (Mercosur).

Read the plate number. Leave out the country, state and city names. Report what is \
visible, even if it doesn't fit those formats. If you can't make out every character, \
answer null instead of guessing."""


class PlateAnswer(BaseModel):
    plate: str | None = Field(
        description="Plate letters and digits without separators, or null if unreadable"
    )


class ClaudePlateReader:
    """Asks a Claude model to read a plate crop.

    This step is optional, so every failure is logged and returned as "no reading".
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        timeout: float = 20,
        client: anthropic.Anthropic | None = None,
    ):
        self.model = model
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        """Create the client on first use, so each worker process has its own."""
        if self._client is None:
            # Without a key, the SDK looks for credentials in the environment
            self._client = anthropic.Anthropic(
                api_key=self._api_key or None, timeout=self._timeout, max_retries=1
            )
        return self._client

    def read(self, crop: np.ndarray) -> str | None:
        """Return the plate in a BGR crop, or None without a usable answer."""
        try:
            return self._ask(crop)
        except Exception as e:
            logger.warning(f"Claude fallback failed: {type(e).__name__}: {e}")
            return None

    def _ask(self, crop: np.ndarray) -> str | None:
        encoded, png = cv2.imencode(".png", crop)
        if not encoded:
            raise ValueError("Could not encode the plate crop")

        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            output_config={"effort": "low"},
            output_format=PlateAnswer,
            # If the model declines, the API retries on another Claude model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": base64.b64encode(png.tobytes()).decode(),
                            },
                        },
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
        )
        answer = response.parsed_output if response.stop_reason == "end_turn" else None
        logger.info(
            f"Claude fallback: {answer.plate if answer else None!r}, "
            f"model={response.model}, stop_reason={response.stop_reason}, "
            f"input_tokens={response.usage.input_tokens}, "
            f"output_tokens={response.usage.output_tokens}"
        )
        if not answer or not answer.plate:
            return None

        plate = re.sub(r"[\s.\-·]", "", answer.plate).upper()
        # Anything else is a sentence or a partial reading, not a plate
        return plate if re.fullmatch(r"[A-Z0-9]{4,10}", plate) else None


def create_claude_reader(settings: Settings) -> ClaudePlateReader | None:
    """Create the reader, or return None if the fallback is turned off."""
    if not settings.claude_fallback_enabled:
        return None
    return ClaudePlateReader(
        settings.claude_model,
        api_key=settings.anthropic_api_key,
        timeout=settings.claude_timeout,
    )
