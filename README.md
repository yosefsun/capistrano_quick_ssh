# Voice Daemon

A local realtime voice conversation daemon for macOS. Speak into your mic, get spoken responses back.

## Architecture

```
Microphone → VAD (Silero) → STT (faster-whisper) → LLM (OpenAI/Stub) → TTS (pyttsx3) → Speaker
```

Each component sits behind an abstract interface (`voice_daemon/providers/base.py`) and can be swapped independently.

### Project Structure

```
voice_daemon/
├── cli.py                      # Click CLI: start, test, devices, doctor
├── config.py                   # Settings from .env / env vars
├── pipeline.py                 # Orchestrator connecting all providers
├── utils.py                    # Logging setup
└── providers/
    ├── base.py                 # Abstract interfaces (VAD, STT, LLM, TTS, Audio)
    ├── vad_silero.py           # Silero VAD
    ├── stt_whisper.py          # faster-whisper (local Whisper)
    ├── llm_openai.py           # OpenAI-compatible API
    ├── llm_stub.py             # Echo stub for testing
    ├── tts_pyttsx3.py          # pyttsx3 (macOS native TTS)
    └── audio_sounddevice.py    # sounddevice mic input
```

### Component Choices

| Layer | Library | Rationale |
|-------|---------|-----------|
| VAD | Silero VAD | Best open-source VAD, small, fast, reliable |
| STT | faster-whisper | Local Whisper via CTranslate2, no server needed |
| LLM | OpenAI SDK | Works with OpenAI, Ollama, LM Studio, vLLM |
| TTS | pyttsx3 | Zero setup on macOS (uses native `say` voices) |
| Audio | sounddevice | Simple, no compile issues on macOS |

## Setup (macOS)

### Prerequisites

- macOS 12+
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

### Install uv (if needed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install

```bash
# Clone and enter the repo
git clone <repo-url>
cd capistrano_quick_ssh

# Create venv and install
uv venv
source .venv/bin/activate
uv pip install -e .

# Copy and edit config
cp .env.example .env
# Edit .env to set your preferences (stub LLM works out of the box)
```

### First-time model downloads

On first run, Silero VAD and faster-whisper models will be downloaded automatically (~200MB total).

## Usage

### Check system readiness

```bash
voice-daemon doctor
```

### List audio devices

```bash
voice-daemon devices
```

### Start voice daemon (live mic)

```bash
voice-daemon start
```

Speak into your microphone. The daemon will:
1. Detect when you start/stop speaking (VAD)
2. Transcribe your speech (STT)
3. Generate a response (LLM)
4. Speak the response aloud (TTS)

Press **Ctrl+C** to stop.

### Test mode (no microphone needed)

```bash
voice-daemon test --text "Hello, how are you?"
```

This sends text directly to the LLM and speaks the response. Great for verifying TTS and LLM work without mic setup.

### Using with a real LLM

Edit `.env`:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
```

Or use a local server (Ollama, LM Studio):

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=not-needed
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.2
```

### Make commands

```bash
make install      # Install dependencies
make run          # Start daemon
make test-text    # Test with sample text
make devices      # List audio devices
make doctor       # System diagnostics
```

## Configuration

All config is via environment variables (or `.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `stub` | `stub` or `openai` |
| `OPENAI_API_KEY` | - | API key for OpenAI-compatible service |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API base URL |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `STT_MODEL_SIZE` | `base` | Whisper model: tiny/base/small/medium/large-v3 |
| `VAD_THRESHOLD` | `0.5` | Speech detection sensitivity (0-1) |
| `AUDIO_SAMPLE_RATE` | `16000` | Audio sample rate in Hz |
| `TTS_RATE` | `180` | Speech rate (words per minute) |
| `LOG_LEVEL` | `INFO` | Logging level |

## Extending

To add a new provider (e.g., a new TTS engine):

1. Create `voice_daemon/providers/tts_new.py`
2. Implement the `TTSProvider` interface from `base.py`
3. Add selection logic in `cli.py:_build_providers()`
4. Add a config variable if needed

All provider interfaces are in `voice_daemon/providers/base.py`.
