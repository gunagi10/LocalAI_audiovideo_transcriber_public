from pathlib import Path

from app.config import AUDIO_DIR, REPORTS_DIR, TEMP_DIR, TRANSCRIPTS_DIR, UPLOADS_DIR, ToolConfig
from app.services.dependencies import (
    collect_dependency_status,
    ensure_temp_directories,
    resolve_transcription_backend_status,
    resolve_ollama_executable,
    resolve_python_executable,
)


def test_ensure_temp_directories_creates_expected_paths():
    created = ensure_temp_directories()

    assert TEMP_DIR in created
    assert UPLOADS_DIR in created
    assert AUDIO_DIR in created
    assert TRANSCRIPTS_DIR in created
    assert REPORTS_DIR in created

    for path in created:
        assert path.exists()
        assert path.is_dir()


def test_resolve_python_executable_prefers_override(tmp_path: Path):
    python_override = tmp_path / "python.exe"
    python_override.write_text("", encoding="utf-8")
    config = ToolConfig(
        python_executable=python_override,
        ollama_executable=None,
        ffmpeg_executable="ffmpeg",
        transcription_backend="faster-whisper",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )

    assert resolve_python_executable(config) == python_override


def test_resolve_ollama_executable_prefers_override(tmp_path: Path):
    ollama_override = tmp_path / "ollama.exe"
    ollama_override.write_text("", encoding="utf-8")
    config = ToolConfig(
        python_executable=None,
        ollama_executable=ollama_override,
        ffmpeg_executable="ffmpeg",
        transcription_backend="faster-whisper",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )

    assert resolve_ollama_executable(config) == ollama_override


def test_resolve_ollama_executable_falls_back_to_path_lookup(monkeypatch):
    discovered_ollama = Path("C:/tools/ollama/ollama.exe")
    config = ToolConfig(
        python_executable=None,
        ollama_executable=None,
        ffmpeg_executable="ffmpeg",
        transcription_backend="faster-whisper",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )
    monkeypatch.setattr("app.services.dependencies.shutil.which", lambda name: str(discovered_ollama) if name == "ollama" else None)

    assert resolve_ollama_executable(config) == discovered_ollama


def test_collect_dependency_status_reports_configured_backend():
    config = ToolConfig(
        python_executable=Path(__file__),
        ollama_executable=Path(__file__),
        ffmpeg_executable="ffmpeg",
        transcription_backend="faster-whisper",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )

    names = {item.name: item for item in collect_dependency_status(config)}

    assert names["python"].available is True
    assert names["ollama"].available is True
    assert "qwen3-vl:8b-instruct-q4_K_M" in names["ollama-model"].details


def test_resolve_transcription_backend_status_reports_supported_backend(monkeypatch):
    config = ToolConfig(
        python_executable=None,
        ollama_executable=None,
        ffmpeg_executable="ffmpeg",
        transcription_backend="faster-whisper",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )
    monkeypatch.setattr("app.services.dependencies.importlib.util.find_spec", lambda name: object())

    status = resolve_transcription_backend_status(config)

    assert status.available is True
    assert status.name == "transcription-backend"


def test_resolve_transcription_backend_status_rejects_unknown_backend():
    config = ToolConfig(
        python_executable=None,
        ollama_executable=None,
        ffmpeg_executable="ffmpeg",
        transcription_backend="unknown-backend",
        whisper_model_size="base",
        whisper_device="cpu",
        whisper_compute_type="int8",
        transcript_chunk_chars=4000,
        ollama_context_length=8192,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
    )

    status = resolve_transcription_backend_status(config)

    assert status.available is False
    assert "Unsupported backend" in status.details
