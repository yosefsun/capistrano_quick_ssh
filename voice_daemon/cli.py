"""CLI entrypoint for voice-daemon."""

from __future__ import annotations

import sys

import click

from voice_daemon.config import Config
from voice_daemon.utils import setup_logging


def _build_providers(config: Config):
    """Instantiate all providers based on config."""
    from voice_daemon.providers.audio_sounddevice import SoundDeviceAudio
    from voice_daemon.providers.stt_whisper import FasterWhisperSTT
    from voice_daemon.providers.tts_pyttsx3 import Pyttsx3TTS
    from voice_daemon.providers.vad_silero import SileroVAD

    audio = SoundDeviceAudio(
        sample_rate=config.sample_rate,
        channels=config.channels,
        block_size=config.block_size,
    )
    vad = SileroVAD(threshold=config.vad_threshold)
    stt = FasterWhisperSTT(model_size=config.stt_model_size)

    if config.llm_provider == "openai":
        from voice_daemon.providers.llm_openai import OpenAILLM
        llm = OpenAILLM(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_model,
        )
    else:
        from voice_daemon.providers.llm_stub import StubLLM
        llm = StubLLM()

    tts = Pyttsx3TTS(rate=config.tts_rate)

    return audio, vad, stt, llm, tts


@click.group()
def main() -> None:
    """Voice Daemon - Local realtime voice conversation assistant."""


@main.command()
def start() -> None:
    """Start the voice daemon (mic → STT → LLM → TTS → speaker)."""
    config = Config.from_env()
    logger = setup_logging(config.log_level)
    logger.info("Starting voice daemon...")

    from voice_daemon.pipeline import VoicePipeline

    audio, vad, stt, llm, tts = _build_providers(config)
    pipeline = VoicePipeline(config, audio, vad, stt, llm, tts)
    pipeline.start()


@main.command()
@click.option("--text", "-t", required=True, help="Text prompt to process")
def test(text: str) -> None:
    """Test mode: process a text prompt through LLM → TTS (no microphone)."""
    config = Config.from_env()
    logger = setup_logging(config.log_level)
    logger.info("Test mode: processing text prompt")

    # For test mode, we only need LLM + TTS
    if config.llm_provider == "openai":
        from voice_daemon.providers.llm_openai import OpenAILLM
        llm = OpenAILLM(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_model,
        )
    else:
        from voice_daemon.providers.llm_stub import StubLLM
        llm = StubLLM()

    from voice_daemon.providers.tts_pyttsx3 import Pyttsx3TTS
    tts = Pyttsx3TTS(rate=config.tts_rate)

    response = llm.generate(text)
    click.echo(f"\nUser: {text}")
    click.echo(f"Assistant: {response}\n")
    tts.speak(response)


@main.command()
def devices() -> None:
    """List available audio input/output devices."""
    from voice_daemon.providers.audio_sounddevice import SoundDeviceAudio

    audio = SoundDeviceAudio()
    devs = audio.list_devices()

    click.echo("\nAudio Devices:")
    click.echo("-" * 70)
    for dev in devs:
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        kind = []
        if in_ch > 0:
            kind.append(f"IN:{in_ch}")
        if out_ch > 0:
            kind.append(f"OUT:{out_ch}")
        click.echo(
            f"  [{dev['index']:2d}] {dev['name']:<45s} {', '.join(kind)}  "
            f"({int(dev['default_samplerate'])}Hz)"
        )
    click.echo()


@main.command()
def doctor() -> None:
    """Check system readiness and diagnose issues."""
    config = Config.from_env()
    setup_logging(config.log_level)
    ok_count = 0
    fail_count = 0

    def check(name: str, fn) -> bool:
        nonlocal ok_count, fail_count
        try:
            result = fn()
            click.echo(f"  [OK] {name}: {result}")
            ok_count += 1
            return True
        except Exception as e:
            click.echo(f"  [FAIL] {name}: {e}")
            fail_count += 1
            return False

    click.echo("\nVoice Daemon Doctor")
    click.echo("=" * 50)

    # Python version
    click.echo("\n1. Python Environment")
    check("Python version", lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

    # Core dependencies
    click.echo("\n2. Core Dependencies")
    check("numpy", lambda: __import__("numpy").__version__)
    check("torch", lambda: __import__("torch").__version__)
    check("sounddevice", lambda: __import__("sounddevice").__version__)
    check("click", lambda: __import__("click").__version__)
    check("pyttsx3", lambda: "installed" if __import__("pyttsx3") else "")
    check("faster_whisper", lambda: "installed" if __import__("faster_whisper") else "")
    check("openai", lambda: __import__("openai").__version__)

    # Audio devices
    click.echo("\n3. Audio Devices")
    def check_audio():
        import sounddevice as sd
        devs = sd.query_devices()
        input_devs = [d for d in devs if d["max_input_channels"] > 0]
        return f"{len(input_devs)} input device(s) found"
    check("Audio input", check_audio)

    # VAD model
    click.echo("\n4. VAD Model")
    def check_vad():
        import torch
        model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        return "Silero VAD loaded"
    check("Silero VAD", check_vad)

    # STT model
    click.echo("\n5. STT Model")
    def check_stt():
        from faster_whisper import WhisperModel
        # Just check if model can be referenced - don't download in doctor
        return f"faster-whisper ready (will download '{config.stt_model_size}' on first use)"
    check("faster-whisper", check_stt)

    # TTS
    click.echo("\n6. TTS Engine")
    def check_tts():
        import pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
        return f"pyttsx3 ready, {len(voices)} voice(s)"
    check("pyttsx3", check_tts)

    # Config
    click.echo("\n7. Configuration")
    check("LLM provider", lambda: config.llm_provider)
    if config.llm_provider == "openai":
        check("OpenAI API key", lambda: "set" if config.openai_api_key else "NOT SET - add OPENAI_API_KEY to .env")
        check("OpenAI model", lambda: config.openai_model)

    # Summary
    click.echo(f"\n{'=' * 50}")
    if fail_count == 0:
        click.echo(f"All {ok_count} checks passed! Ready to run.")
    else:
        click.echo(f"{ok_count} passed, {fail_count} failed. Fix issues above.")
    click.echo()
