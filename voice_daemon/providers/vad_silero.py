"""Silero VAD provider - reliable open-source voice activity detection."""

from __future__ import annotations

import logging

import numpy as np
import torch
from numpy.typing import NDArray

from voice_daemon.providers.base import VADProvider

logger = logging.getLogger("voice_daemon.vad")


class SileroVAD(VADProvider):
    """Voice activity detection using Silero VAD model."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        logger.info("Loading Silero VAD model...")
        self.model, _ = torch.hub.load(
            "snakers4/silero-vad",
            "silero_vad",
            trust_repo=True,
        )
        self.model.eval()
        logger.info("Silero VAD ready (threshold=%.2f)", threshold)

    def is_speech(self, audio_chunk: NDArray[np.float32], sample_rate: int) -> bool:
        """Check if audio chunk contains speech."""
        tensor = torch.from_numpy(audio_chunk)
        if tensor.dim() > 1:
            tensor = tensor.mean(dim=-1)
        confidence = self.model(tensor, sample_rate).item()
        return confidence >= self.threshold

    def reset(self) -> None:
        """Reset model state between utterances."""
        self.model.reset_states()
