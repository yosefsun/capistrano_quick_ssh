"""Audio I/O provider using sounddevice (PortAudio wrapper)."""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray

from voice_daemon.providers.base import AudioInputProvider

logger = logging.getLogger("voice_daemon.audio")


class SoundDeviceAudio(AudioInputProvider):
    """Microphone input using sounddevice."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1, block_size: int = 480) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self._stream: sd.InputStream | None = None
        logger.info(
            "Audio input configured: %dHz, %dch, block=%d samples",
            sample_rate, channels, block_size,
        )

    def start(self, callback: Callable[[NDArray[np.float32]], None]) -> None:
        """Start audio capture stream."""
        def _sd_callback(
            indata: NDArray[np.float32],
            frames: int,
            time_info: Any,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.warning("Audio status: %s", status)
            # indata is (frames, channels) - flatten to mono
            audio = indata[:, 0].copy() if self.channels == 1 else indata.copy().flatten()
            callback(audio)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            callback=_sd_callback,
        )
        self._stream.start()
        logger.info("Microphone stream started")

    def stop(self) -> None:
        """Stop audio capture stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            logger.info("Microphone stream stopped")

    def list_devices(self) -> list[dict]:
        """List available audio devices."""
        devices = sd.query_devices()
        result = []
        for i, dev in enumerate(devices):
            result.append({
                "index": i,
                "name": dev["name"],
                "max_input_channels": dev["max_input_channels"],
                "max_output_channels": dev["max_output_channels"],
                "default_samplerate": dev["default_samplerate"],
            })
        return result
