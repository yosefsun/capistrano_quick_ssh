"""Configuration management via environment variables and .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _load_env() -> None:
    """Load .env file from project root if it exists."""
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        load_dotenv(env_path)


@dataclass(frozen=True)
class Config:
    """Application configuration, loaded from environment variables."""

    # LLM
    llm_provider: str = "stub"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # STT
    stt_model_size: str = "base"

    # VAD
    vad_threshold: float = 0.5

    # Audio
    sample_rate: int = 16000
    channels: int = 1
    block_duration_ms: int = 30

    # TTS
    tts_rate: int = 180

    # Logging
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Config:
        """Create config from environment variables."""
        _load_env()
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "stub"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            stt_model_size=os.getenv("STT_MODEL_SIZE", "base"),
            vad_threshold=float(os.getenv("VAD_THRESHOLD", "0.5")),
            sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
            channels=int(os.getenv("AUDIO_CHANNELS", "1")),
            block_duration_ms=int(os.getenv("AUDIO_BLOCK_DURATION_MS", "30")),
            tts_rate=int(os.getenv("TTS_RATE", "180")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )

    @property
    def block_size(self) -> int:
        """Number of audio samples per block."""
        return int(self.sample_rate * self.block_duration_ms / 1000)
