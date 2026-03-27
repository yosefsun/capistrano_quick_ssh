"""Pipeline orchestrator - connects VAD → STT → LLM → TTS."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np
from numpy.typing import NDArray

from voice_daemon.config import Config
from voice_daemon.providers.base import (
    AudioInputProvider,
    LLMProvider,
    STTProvider,
    TTSProvider,
    VADProvider,
)

logger = logging.getLogger("voice_daemon.pipeline")

# After this many consecutive non-speech blocks, consider the utterance done
SILENCE_BLOCKS_THRESHOLD = 30  # ~900ms at 30ms blocks
# Minimum speech blocks to consider a valid utterance
MIN_SPEECH_BLOCKS = 10  # ~300ms at 30ms blocks


class VoicePipeline:
    """Main pipeline: mic → VAD → STT → LLM → TTS → speaker."""

    def __init__(
        self,
        config: Config,
        audio: AudioInputProvider,
        vad: VADProvider,
        stt: STTProvider,
        llm: LLMProvider,
        tts: TTSProvider,
    ) -> None:
        self.config = config
        self.audio = audio
        self.vad = vad
        self.stt = stt
        self.llm = llm
        self.tts = tts

        self._running = False
        self._speech_buffer: list[NDArray[np.float32]] = []
        self._silence_count = 0
        self._is_speaking = False
        self._history: list[dict[str, str]] = []
        self._processing_lock = threading.Lock()

    def start(self) -> None:
        """Start the voice pipeline."""
        logger.info("Starting voice pipeline...")
        self._running = True
        self._speech_buffer = []
        self._silence_count = 0

        self.audio.start(self._on_audio_block)
        logger.info("Pipeline running. Speak into your microphone. Ctrl+C to stop.")

        try:
            while self._running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the voice pipeline."""
        self._running = False
        self.audio.stop()
        logger.info("Voice pipeline stopped")

    def process_text(self, text: str) -> str:
        """Process a text prompt through LLM → TTS (test mode)."""
        logger.info("Processing text: %s", text)
        response = self.llm.generate(text, self._history)
        self._history.append({"role": "user", "content": text})
        self._history.append({"role": "assistant", "content": response})
        self.tts.speak(response)
        return response

    def _on_audio_block(self, audio_chunk: NDArray[np.float32]) -> None:
        """Called for each audio block from the microphone."""
        if not self._running or self._is_speaking:
            return

        is_speech = self.vad.is_speech(audio_chunk, self.config.sample_rate)

        if is_speech:
            self._speech_buffer.append(audio_chunk)
            self._silence_count = 0
        else:
            if self._speech_buffer:
                self._silence_count += 1

                if self._silence_count >= SILENCE_BLOCKS_THRESHOLD:
                    if len(self._speech_buffer) >= MIN_SPEECH_BLOCKS:
                        # Process the utterance in a separate thread to not block audio
                        audio_data = np.concatenate(self._speech_buffer)
                        threading.Thread(
                            target=self._process_utterance,
                            args=(audio_data,),
                            daemon=True,
                        ).start()
                    else:
                        logger.debug(
                            "Discarding short utterance (%d blocks)",
                            len(self._speech_buffer),
                        )

                    self._speech_buffer = []
                    self._silence_count = 0
                    self.vad.reset()

    def _process_utterance(self, audio: NDArray[np.float32]) -> None:
        """Process a complete utterance: STT → LLM → TTS."""
        with self._processing_lock:
            self._is_speaking = True
            try:
                duration = len(audio) / self.config.sample_rate
                logger.info("Processing utterance (%.1fs)...", duration)

                # STT
                text = self.stt.transcribe(audio, self.config.sample_rate)
                if not text.strip():
                    logger.info("Empty transcription, skipping")
                    return

                # LLM
                response = self.llm.generate(text, self._history)
                self._history.append({"role": "user", "content": text})
                self._history.append({"role": "assistant", "content": response})

                # Keep history manageable
                if len(self._history) > 20:
                    self._history = self._history[-20:]

                # TTS
                self.tts.speak(response)

            except Exception:
                logger.exception("Error processing utterance")
            finally:
                self._is_speaking = False
