from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import shutil
import sys

from app.config import AUDIO_DIR, REPORTS_DIR, TEMP_DIR, TRANSCRIPTS_DIR, UPLOADS_DIR, ToolConfig


@dataclass(frozen=True)
class DependencyStatus:
    name: str
    available: bool
    details: str


def ensure_temp_directories() -> list[Path]:
    directories = [TEMP_DIR, UPLOADS_DIR, AUDIO_DIR, TRANSCRIPTS_DIR, REPORTS_DIR]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def resolve_python_executable(config: ToolConfig) -> Path | None:
    candidate = config.python_executable or Path(sys.executable)
    return candidate if candidate.exists() else None


def resolve_ollama_executable(config: ToolConfig) -> Path | None:
    if config.ollama_executable:
        return config.ollama_executable if config.ollama_executable.exists() else None

    ollama_on_path = shutil.which("ollama")
    return Path(ollama_on_path) if ollama_on_path else None


def resolve_transcription_backend_status(config: ToolConfig) -> DependencyStatus:
    if config.transcription_backend != "faster-whisper":
        return DependencyStatus(
            name="transcription-backend",
            available=False,
            details=f"Unsupported backend configured: {config.transcription_backend}",
        )

    module_available = importlib.util.find_spec("faster_whisper") is not None
    details = (
        f"Configured backend: {config.transcription_backend}"
        if module_available
        else "Configured backend faster-whisper is not importable in this Python environment"
    )
    return DependencyStatus(
        name="transcription-backend",
        available=module_available,
        details=details,
    )


def collect_dependency_status(config: ToolConfig) -> list[DependencyStatus]:
    python_path = resolve_python_executable(config)
    ollama_path = resolve_ollama_executable(config)
    ffmpeg_path = shutil.which(config.ffmpeg_executable)

    return [
        DependencyStatus(
            name="python",
            available=python_path is not None,
            details=str(python_path) if python_path else "Python executable not found",
        ),
        DependencyStatus(
            name="ollama",
            available=ollama_path is not None,
            details=str(ollama_path) if ollama_path else "Ollama executable not found",
        ),
        DependencyStatus(
            name="ffmpeg",
            available=ffmpeg_path is not None,
            details=ffmpeg_path or "ffmpeg not found on PATH",
        ),
        resolve_transcription_backend_status(config),
        DependencyStatus(
            name="ollama-model",
            available=bool(config.ollama_model),
            details=f"Configured model: {config.ollama_model}",
        ),
    ]
