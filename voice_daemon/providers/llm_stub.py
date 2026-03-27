"""Stub LLM provider for testing without an API key."""

from __future__ import annotations

import logging

from voice_daemon.providers.base import LLMProvider

logger = logging.getLogger("voice_daemon.llm")


class StubLLM(LLMProvider):
    """Echo-based LLM for testing the pipeline without a real API."""

    def __init__(self) -> None:
        logger.info("Stub LLM ready (echo mode)")

    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> str:
        """Echo the prompt back as a response."""
        response = f"I heard you say: {prompt}"
        logger.info("Stub LLM response: %s", response)
        return response
