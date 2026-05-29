from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_DIR = BASE_DIR / "temp"
UPLOADS_DIR = TEMP_DIR / "uploads"
AUDIO_DIR = TEMP_DIR / "audio"
TRANSCRIPTS_DIR = TEMP_DIR / "transcripts"
REPORTS_DIR = TEMP_DIR / "reports"
SUPPORTED_UPLOAD_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
}
NORMALIZED_AUDIO_EXTENSION = ".wav"
NORMALIZED_AUDIO_SAMPLE_RATE = 16000
NORMALIZED_AUDIO_CHANNELS = 1
DEFAULT_TRANSCRIPT_CHUNK_CHARS = 4000
DEFAULT_OLLAMA_CONTEXT_LENGTH = 8192


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    if not value:
        return None
    return Path(value).expanduser()


@dataclass(frozen=True)
class ToolConfig:
    python_executable: Path | None
    ollama_executable: Path | None
    ffmpeg_executable: str
    transcription_backend: str
    whisper_model_size: str
    whisper_device: str
    whisper_compute_type: str
    transcript_chunk_chars: int
    ollama_context_length: int
    ollama_model: str


def load_tool_config() -> ToolConfig:
    return ToolConfig(
        python_executable=_env_path("MEETING_ASSISTANT_PYTHON"),
        ollama_executable=_env_path("MEETING_ASSISTANT_OLLAMA"),
        ffmpeg_executable=os.getenv("MEETING_ASSISTANT_FFMPEG", "ffmpeg"),
        transcription_backend=os.getenv(
            "MEETING_ASSISTANT_TRANSCRIPTION_BACKEND",
            "faster-whisper",
        ),
        whisper_model_size=os.getenv("MEETING_ASSISTANT_WHISPER_MODEL", "base"),
        whisper_device=os.getenv("MEETING_ASSISTANT_WHISPER_DEVICE", "cpu"),
        whisper_compute_type=os.getenv("MEETING_ASSISTANT_WHISPER_COMPUTE_TYPE", "int8"),
        transcript_chunk_chars=int(
            os.getenv("MEETING_ASSISTANT_TRANSCRIPT_CHUNK_CHARS", str(DEFAULT_TRANSCRIPT_CHUNK_CHARS))
        ),
        ollama_context_length=int(
            os.getenv("MEETING_ASSISTANT_OLLAMA_CONTEXT_LENGTH", str(DEFAULT_OLLAMA_CONTEXT_LENGTH))
        ),
        ollama_model=os.getenv("MEETING_ASSISTANT_OLLAMA_MODEL", "qwen3-vl:8b-instruct-q4_K_M"),
    )
