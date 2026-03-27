"""Abstract base classes for all providers.

Each provider interface is minimal and focused. Implementations can be
swapped by changing config without modifying the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class VADProvider(ABC):
    """Voice Activity Detection provider."""

    @abstractmethod
    def is_speech(self, audio_chunk: NDArray[np.float32], sample_rate: int) -> bool:
        """Return True if the audio chunk contains speech."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state between utterances."""


class STTProvider(ABC):
    """Speech-to-Text provider."""

    @abstractmethod
    def transcribe(self, audio: NDArray[np.float32], sample_rate: int) -> str:
        """Transcribe audio array to text."""


class LLMProvider(ABC):
    """Large Language Model provider."""

    @abstractmethod
    def generate(self, prompt: str, history: list[dict[str, str]] | None = None) -> str:
        """Generate a text response given a prompt and optional history."""


class TTSProvider(ABC):
    """Text-to-Speech provider."""

    @abstractmethod
    def speak(self, text: str) -> None:
        """Synthesize and play speech from text.

        This is a blocking call - it returns after playback completes.
        """


class AudioInputProvider(ABC):
    """Microphone / audio input provider."""

    @abstractmethod
    def start(self, callback) -> None:
        """Start capturing audio. callback(audio_chunk: NDArray) is called per block."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing audio."""

    @abstractmethod
    def list_devices(self) -> list[dict]:
        """List available input devices."""
