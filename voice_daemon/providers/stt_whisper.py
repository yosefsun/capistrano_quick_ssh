"""Speech-to-Text using faster-whisper (local CTranslate2 Whisper)."""

from __future__ import annotations

import logging

import numpy as np
from faster_whisper import WhisperModel
from numpy.typing import NDArray

from voice_daemon.providers.base import STTProvider

logger = logging.getLogger("voice_daemon.stt")


class FasterWhisperSTT(STTProvider):
    """Local speech-to-text using faster-whisper."""

    def __init__(self, model_size: str = "base") -> None:
        logger.info("Loading faster-whisper model '%s'...", model_size)
        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
        )
        logger.info("faster-whisper ready")

    def transcribe(self, audio: NDArray[np.float32], sample_rate: int) -> str:
        """Transcribe audio to text."""
        segments, info = self.model.transcribe(
            audio,
            beam_size=3,
            language="en",
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments)
        logger.info("Transcribed (%.1fs audio): %s", info.duration, text)
        return text
