"""LLM provider using OpenAI-compatible API.

Works with: OpenAI, Ollama, LM Studio, vLLM, etc.
"""

from __future__ import annotations

import logging

from openai import OpenAI

from voice_daemon.providers.base import LLMProvider

logger = logging.getLogger("voice_daemon.llm")

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Keep responses concise and conversational. "
    "Respond in 1-3 sentences unless asked for more detail."
)


class OpenAILLM(LLMProvider):
    """LLM via OpenAI-compatible API."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        logger.info("OpenAI LLM ready (model=%s, base_url=%s)", model, base_url)

    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> str:
        """Generate response via chat completions API."""
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        logger.debug("Sending to LLM: %s", prompt[:100])
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=256,
        )
        text = response.choices[0].message.content or ""
        logger.info("LLM response: %s", text[:100])
        return text
