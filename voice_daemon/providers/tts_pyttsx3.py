"""TTS provider using pyttsx3 (uses macOS nsss / say command)."""

from __future__ import annotations

import logging

import pyttsx3

from voice_daemon.providers.base import TTSProvider

logger = logging.getLogger("voice_daemon.tts")


class Pyttsx3TTS(TTSProvider):
    """Text-to-speech using pyttsx3 (macOS native voices)."""

    def __init__(self, rate: int = 180) -> None:
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        voices = self.engine.getProperty("voices")
        if voices:
            logger.info("TTS voices available: %d", len(voices))
        logger.info("pyttsx3 TTS ready (rate=%d)", rate)

    def speak(self, text: str) -> None:
        """Synthesize and play speech."""
        logger.info("Speaking: %s", text[:80])
        self.engine.say(text)
        self.engine.runAndWait()
