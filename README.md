# Local Meeting Assistant

Offline/local AI meeting intelligence assistant for turning audio or video recordings into detailed Markdown meeting reports.

## Project Status

- [ ] Idea
- [ ] Planning
- [x] Prototype
- [ ] MVP
- [ ] Production candidate
- [ ] Production

## Purpose

This project helps a single local user upload a meeting recording, process it fully offline, and generate a structured meeting report with summaries, action items, decisions, unresolved questions, and analysis.

## Target User

The current MVP is designed for one local user running the app on their own machine.

## Core Workflow

1. User uploads a local audio or video file.
2. System converts media to normalized audio, transcribes locally, chunks long transcripts, and summarizes through Ollama.
3. System displays and exports a detailed Markdown meeting report.

## Tech Stack

- Language: Python 3.13
- Framework: Streamlit
- Database/storage: Temporary local workspace only
- External services: Ollama, `qwen3-vl:8b-instruct-q4_K_M`, `faster-whisper`, `ffmpeg`
- Deployment target: Local machine only

## Setup

The current scaffold assumes these local tools are already available:

- `ffmpeg` on PATH
- Ollama installed locally
- Python installed locally

Create and use the project-local virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit pytest faster-whisper
```

Optional environment variables for explicit executable paths:

- `MEETING_ASSISTANT_PYTHON`
- `MEETING_ASSISTANT_OLLAMA`
- `MEETING_ASSISTANT_FFMPEG`
- `MEETING_ASSISTANT_OLLAMA_MODEL`
- `MEETING_ASSISTANT_TRANSCRIPTION_BACKEND`
- `MEETING_ASSISTANT_WHISPER_MODEL`
- `MEETING_ASSISTANT_WHISPER_DEVICE`
- `MEETING_ASSISTANT_WHISPER_COMPUTE_TYPE`

Example PowerShell session:

```powershell
$env:MEETING_ASSISTANT_PYTHON="$PWD\.venv\Scripts\python.exe"
$env:MEETING_ASSISTANT_OLLAMA='C:\path\to\ollama.exe'
```

Current scaffold layout is intentionally small:

- `app/config.py`
- `app/ui/streamlit_app.py`
- `app/services/dependencies.py`
- `app/services/pipeline.py`
- `tests/test_dependencies.py`
- `tests/test_pipeline.py`

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\ui\streamlit_app.py
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Public Repository Layout

- `app/config.py`
- `app/ui/streamlit_app.py`
- `app/services/dependencies.py`
- `app/services/pipeline.py`
- `tests/test_dependencies.py`
- `tests/test_pipeline.py`
