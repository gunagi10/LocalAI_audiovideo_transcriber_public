from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import re
import subprocess
from typing import Callable
from urllib import error, request
import uuid

from app.config import (
    AUDIO_DIR,
    NORMALIZED_AUDIO_CHANNELS,
    NORMALIZED_AUDIO_EXTENSION,
    NORMALIZED_AUDIO_SAMPLE_RATE,
    REPORTS_DIR,
    SUPPORTED_UPLOAD_EXTENSIONS,
    TRANSCRIPTS_DIR,
    UPLOADS_DIR,
)


CHUNK_SUMMARY_PROMPT = """
You are helping create a detailed meeting report from a transcript chunk.
Summarize the chunk carefully and avoid dropping important facts.
Return only Markdown bullet points under the following headings:
- key discussion points
- action items
- decisions made
- unresolved questions
- analysis
Do not include a thinking trace.
Do not include preamble text.
Do not include emojis.
Do not include any headings other than the requested section headings.
""".strip()


FINAL_REPORT_PROMPT = """
You are combining chunk summaries into a final meeting report.
Your job is to preserve details, not compress them away.
Produce a Markdown report using exactly these headings in this order:
- Executive Summary
- Key Discussion Points
- Action Items
- Decisions Made
- Unresolved Questions
- Analysis
Rules:
- Every section must contain bullet points only.
- Preserve all materially important facts, commitments, concerns, decisions, open questions, and follow-ups from the chunk summaries.
- Prefer more comprehensive bullet coverage over shorter summaries.
- Merge duplicates when they are truly redundant, but do not remove distinct details just to make the report shorter.
- The final section, Analysis, must be Gemma's own analysis of the whole meeting and report.
""".strip()


@dataclass
class MeetingReport:
    executive_summary: list[str] = field(default_factory=list)
    key_discussion_points: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    decisions_made: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    analysis: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SavedUpload:
    original_filename: str
    saved_path: Path
    extension: str
    size_bytes: int


@dataclass(frozen=True)
class NormalizedAudio:
    source_path: Path
    output_path: Path
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class TranscriptResult:
    audio_path: Path
    transcript_path: Path
    text: str
    language: str | None
    segment_count: int


@dataclass(frozen=True)
class TranscriptChunk:
    index: int
    text: str
    char_count: int


@dataclass(frozen=True)
class ChunkSummary:
    chunk_index: int
    source_char_count: int
    summary_markdown: str


@dataclass(frozen=True)
class ChunkSummariesResult:
    summaries: list[ChunkSummary]
    combined_markdown: str
    output_path: Path


@dataclass(frozen=True)
class FinalReportResult:
    markdown: str
    output_path: Path
    raw_output_path: Path | None = None


class PipelineError(Exception):
    """Base exception for deterministic pipeline failures."""


class UnsupportedMediaError(PipelineError):
    """Raised when the uploaded file extension is not supported."""


class MediaNormalizationError(PipelineError):
    """Raised when ffmpeg fails to create normalized audio."""


class TranscriptionError(PipelineError):
    """Raised when local transcription fails."""


class SummarizationError(PipelineError):
    """Raised when local chunk summarization fails."""


class ReportGenerationError(PipelineError):
    """Raised when final report generation fails."""


def sanitize_filename(filename: str) -> str:
    candidate = Path(filename).name.strip()
    if not candidate:
        candidate = "upload"

    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate)
    return sanitized or "upload"


def is_supported_media_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_UPLOAD_EXTENSIONS


def save_uploaded_media(filename: str, content: bytes, uploads_dir: Path = UPLOADS_DIR) -> SavedUpload:
    if not is_supported_media_file(filename):
        raise UnsupportedMediaError(
            f"Unsupported file type for '{filename}'. Supported formats: "
            f"{', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}"
        )

    uploads_dir.mkdir(parents=True, exist_ok=True)

    sanitized_name = sanitize_filename(filename)
    extension = Path(sanitized_name).suffix.lower()
    stem = Path(sanitized_name).stem or "upload"
    unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{extension}"
    saved_path = uploads_dir / unique_name
    saved_path.write_bytes(content)

    return SavedUpload(
        original_filename=filename,
        saved_path=saved_path,
        extension=extension,
        size_bytes=len(content),
    )


def normalize_media_to_audio(
    source_path: Path,
    ffmpeg_executable: str,
    audio_dir: Path = AUDIO_DIR,
    sample_rate: int = NORMALIZED_AUDIO_SAMPLE_RATE,
    channels: int = NORMALIZED_AUDIO_CHANNELS,
) -> NormalizedAudio:
    audio_dir.mkdir(parents=True, exist_ok=True)

    output_path = audio_dir / f"{source_path.stem}_normalized{NORMALIZED_AUDIO_EXTENSION}"
    command = [
        ffmpeg_executable,
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if result.returncode != 0:
        stderr = result.stderr.strip() or "ffmpeg failed without stderr output"
        raise MediaNormalizationError(stderr)

    if not output_path.exists():
        raise MediaNormalizationError("ffmpeg reported success but no normalized audio file was created")

    return NormalizedAudio(
        source_path=source_path,
        output_path=output_path,
        sample_rate=sample_rate,
        channels=channels,
    )


def _load_whisper_model_class():
    try:
        module = importlib.import_module("faster_whisper")
    except ImportError as exc:
        raise TranscriptionError(
            "faster-whisper is not available in the current Python environment"
        ) from exc

    return module.WhisperModel


def transcribe_audio(
    audio_path: Path,
    model_size: str,
    transcripts_dir: Path = TRANSCRIPTS_DIR,
    device: str = "cpu",
    compute_type: str = "int8",
) -> TranscriptResult:
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    whisper_model_class = _load_whisper_model_class()

    try:
        whisper_model = whisper_model_class(
            model_size,
            device=device,
            compute_type=compute_type,
        )
        segments, info = whisper_model.transcribe(
            str(audio_path),
            vad_filter=True,
        )
    except Exception as exc:  # pragma: no cover - safety wrapper around external runtime
        raise TranscriptionError(f"Local transcription failed: {exc}") from exc

    text_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
    transcript_text = "\n".join(text_parts).strip()

    if not transcript_text:
        raise TranscriptionError("Local transcription completed but produced no transcript text")

    transcript_path = transcripts_dir / f"{audio_path.stem}.txt"
    transcript_path.write_text(transcript_text, encoding="utf-8")

    return TranscriptResult(
        audio_path=audio_path,
        transcript_path=transcript_path,
        text=transcript_text,
        language=getattr(info, "language", None),
        segment_count=len(text_parts),
    )


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    words = block.split()
    if not words:
        return []

    chunks: list[str] = []
    current_words: list[str] = []

    for word in words:
        if len(word) > max_chars:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []

            start = 0
            while start < len(word):
                chunks.append(word[start : start + max_chars])
                start += max_chars
            continue

        candidate = " ".join([*current_words, word]).strip()
        if current_words and len(candidate) > max_chars:
            chunks.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_transcript_text(text: str, max_chars: int) -> list[TranscriptChunk]:
    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    blocks = [block.strip() for block in re.split(r"\n\s*\n", cleaned_text) if block.strip()]
    chunk_texts: list[str] = []
    current_parts: list[str] = []

    for block in blocks:
        if len(block) > max_chars:
            if current_parts:
                chunk_texts.append("\n\n".join(current_parts))
                current_parts = []
            chunk_texts.extend(_split_oversized_block(block, max_chars))
            continue

        candidate_parts = [*current_parts, block]
        candidate_text = "\n\n".join(candidate_parts)
        if current_parts and len(candidate_text) > max_chars:
            chunk_texts.append("\n\n".join(current_parts))
            current_parts = [block]
        else:
            current_parts = candidate_parts

    if current_parts:
        chunk_texts.append("\n\n".join(current_parts))

    return [
        TranscriptChunk(index=index, text=chunk_text, char_count=len(chunk_text))
        for index, chunk_text in enumerate(chunk_texts, start=1)
    ]


def _clean_ollama_output(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""

    lower_cleaned = cleaned.lower()
    done_marker = "...done thinking."
    done_index = lower_cleaned.find(done_marker)
    if done_index != -1:
        cleaned = cleaned[done_index + len(done_marker) :].strip()
        lower_cleaned = cleaned.lower()

    if lower_cleaned.startswith("thinking..."):
        parts = cleaned.splitlines()
        filtered_lines: list[str] = []
        skipping = True
        for line in parts:
            normalized = line.strip().lower()
            if skipping and (
                normalized.startswith("### summary")
                or normalized.startswith("####")
                or normalized.startswith("## ")
                or normalized.startswith("executive summary")
                or normalized.startswith("key discussion points")
                or normalized.startswith("action items")
                or normalized.startswith("decisions made")
                or normalized.startswith("unresolved questions")
                or normalized.startswith("analysis")
            ):
                skipping = False

            if not skipping:
                filtered_lines.append(line)

        cleaned = "\n".join(filtered_lines).strip() or cleaned

    return cleaned


def _generate_with_ollama(
    prompt: str,
    ollama_model: str,
    context_length: int,
) -> str:
    payload = json.dumps(
        {
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": context_length,
            },
        }
    ).encode("utf-8")
    ollama_request = request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(ollama_request, timeout=600) as response:
            response_payload = json.loads(response.read().decode("utf-8", errors="replace"))
    except error.URLError as exc:
        raise SummarizationError(f"Could not reach local Ollama API: {exc}") from exc
    except TimeoutError as exc:
        raise SummarizationError("Local Ollama API request timed out") from exc

    generated = str(response_payload.get("response", "")).strip()
    return _clean_ollama_output(generated)


def summarize_transcript_chunks(
    chunks: list[TranscriptChunk],
    ollama_model: str,
    context_length: int,
    output_stem: str,
    reports_dir: Path = REPORTS_DIR,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ChunkSummariesResult:
    if not chunks:
        raise SummarizationError("No transcript chunks were available for summarization")

    reports_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[ChunkSummary] = []
    combined_sections: list[str] = ["# Chunk Summaries", ""]

    total_chunks = len(chunks)
    for chunk in chunks:
        if progress_callback is not None:
            progress_callback(chunk.index, total_chunks)
        prompt = (
            f"{CHUNK_SUMMARY_PROMPT}\n\n"
            f"Transcript chunk {chunk.index}:\n"
            f"{chunk.text}"
        )
        summary_markdown = _generate_with_ollama(
            prompt=prompt,
            ollama_model=ollama_model,
            context_length=context_length,
        ).strip()
        if not summary_markdown:
            raise SummarizationError(f"Chunk {chunk.index} summarization returned no output")

        chunk_summary = ChunkSummary(
            chunk_index=chunk.index,
            source_char_count=chunk.char_count,
            summary_markdown=summary_markdown,
        )
        summaries.append(chunk_summary)
        combined_sections.extend(
            [
                f"## Chunk {chunk.index}",
                f"Source chars: {chunk.char_count}",
                "",
                summary_markdown,
                "",
            ]
        )

    combined_markdown = "\n".join(combined_sections).strip()
    output_path = reports_dir / f"{output_stem}_chunk_summaries.md"
    output_path.write_text(combined_markdown, encoding="utf-8")

    return ChunkSummariesResult(
        summaries=summaries,
        combined_markdown=combined_markdown,
        output_path=output_path,
    )


REPORT_SECTION_TITLES = [
    "Executive Summary",
    "Key Discussion Points",
    "Action Items",
    "Decisions Made",
    "Unresolved Questions",
    "Analysis",
]


def _find_heading_line_index(lines: list[str], title: str) -> int | None:
    normalized_title = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()

    for index, line in enumerate(lines):
        candidate = line.strip()
        if not candidate:
            continue

        # Accept headings like:
        # ## Executive Summary
        # Executive Summary:
        # **Executive Summary**
        cleaned = candidate.strip("*").strip()
        cleaned = re.sub(r"^#+\s*", "", cleaned).strip()
        cleaned = cleaned.rstrip(":").strip()
        normalized_candidate = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        if normalized_candidate == normalized_title:
            return index

    return None


def _normalize_final_report_markdown(markdown: str) -> str:
    stripped = markdown.strip()
    if not stripped:
        raise ReportGenerationError("Final report generation returned no output")

    lines = stripped.splitlines()
    section_ranges: list[tuple[str, int, int]] = []
    current_index = -1

    for title in REPORT_SECTION_TITLES:
        line_index = _find_heading_line_index(lines, title)
        if line_index is None:
            raise ReportGenerationError(f"Final report is missing required heading: ## {title}")
        if line_index < current_index:
            raise ReportGenerationError("Final report headings were not returned in the expected order")
        current_index = line_index
        section_ranges.append((title, line_index, -1))

    normalized_sections: list[str] = []
    for idx, (title, start, _) in enumerate(section_ranges):
        end = section_ranges[idx + 1][1] if idx + 1 < len(section_ranges) else len(lines)
        body_lines = [line.rstrip() for line in lines[start + 1 : end]]
        normalized_body_lines: list[str] = []
        has_bullets = False
        for line in body_lines:
            stripped_line = line.lstrip()
            if stripped_line.startswith("* "):
                indent = len(line) - len(line.lstrip())
                normalized_line = (" " * indent) + "- " + stripped_line[2:]
                normalized_body_lines.append(normalized_line)
                has_bullets = True
            else:
                normalized_body_lines.append(line)
                if stripped_line.startswith("- "):
                    has_bullets = True

        section_body = "\n".join(normalized_body_lines).strip()
        if not has_bullets:
            raise ReportGenerationError(f"Final report section lacks bullet points: ## {title}")

        normalized_sections.extend([f"## {title}", section_body, ""])

    return "\n".join(normalized_sections).strip()


def generate_final_report(
    chunk_summaries_markdown: str,
    ollama_model: str,
    context_length: int,
    output_stem: str,
    reports_dir: Path = REPORTS_DIR,
    progress_callback: Callable[[str], None] | None = None,
) -> FinalReportResult:
    if not chunk_summaries_markdown.strip():
        raise ReportGenerationError("Chunk summaries markdown was empty")

    reports_dir.mkdir(parents=True, exist_ok=True)
    if progress_callback is not None:
        progress_callback("Preparing final report prompt.")
    prompt = (
        f"{FINAL_REPORT_PROMPT}\n\n"
        "Use the following chunk summaries as source material for the final meeting report.\n\n"
        f"{chunk_summaries_markdown}"
    )
    raw_output_path = reports_dir / f"{output_stem}_final_report_raw.txt"
    try:
        if progress_callback is not None:
            progress_callback("Requesting final report from Ollama.")
        raw_markdown = _generate_with_ollama(
            prompt=prompt,
            ollama_model=ollama_model,
            context_length=context_length,
        )
    except SummarizationError as exc:
        raise ReportGenerationError(f"Final report generation failed: {exc}") from exc

    raw_output_path.write_text(raw_markdown, encoding="utf-8")
    if progress_callback is not None:
        progress_callback("Validating final report structure.")
    markdown = _normalize_final_report_markdown(raw_markdown)

    output_path = reports_dir / f"{output_stem}_final_report.md"
    output_path.write_text(markdown, encoding="utf-8")

    return FinalReportResult(
        markdown=markdown,
        output_path=output_path,
        raw_output_path=raw_output_path,
    )


def build_markdown_report(report: MeetingReport) -> str:
    sections = [
        ("Executive Summary", report.executive_summary),
        ("Key Discussion Points", report.key_discussion_points),
        ("Action Items", report.action_items),
        ("Decisions Made", report.decisions_made),
        ("Unresolved Questions", report.unresolved_questions),
        ("Analysis", report.analysis),
    ]

    lines: list[str] = []
    for title, items in sections:
        lines.append(f"## {title}")
        if items:
            lines.extend(f"- {item}" for item in items)
        else:
            lines.append("- None captured.")
        lines.append("")

    return "\n".join(lines).strip()
