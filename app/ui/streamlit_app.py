from __future__ import annotations

from app.config import load_tool_config
from app.services.dependencies import collect_dependency_status, ensure_temp_directories
from app.services.pipeline import (
    chunk_transcript_text,
    MediaNormalizationError,
    ReportGenerationError,
    SummarizationError,
    TranscriptionError,
    UnsupportedMediaError,
    generate_final_report,
    normalize_media_to_audio,
    save_uploaded_media,
    summarize_transcript_chunks,
    transcribe_audio,
)

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Local Meeting Assistant", layout="wide")
    st.title("Local Meeting Assistant")
    st.caption("Offline-first meeting reporting pipeline")

    ensure_temp_directories()
    config = load_tool_config()
    dependency_status = collect_dependency_status(config)

    st.subheader("Current Status")
    st.write(
        "This MVP slice supports local file upload, `ffmpeg` normalization, and "
        "offline transcription with `faster-whisper`, deterministic transcript chunking, "
        "local Ollama chunk summarization, and final report assembly."
    )

    st.subheader("Configured Defaults")
    st.code(
        "\n".join(
            [
                f"Transcription backend: {config.transcription_backend}",
                f"Whisper model size: {config.whisper_model_size}",
                f"Whisper device: {config.whisper_device}",
                f"Whisper compute type: {config.whisper_compute_type}",
                f"Transcript chunk target chars: {config.transcript_chunk_chars}",
                f"Ollama model: {config.ollama_model}",
                f"Python executable override: {config.python_executable or 'auto-detect'}",
                f"Ollama executable override: {config.ollama_executable or 'auto-detect'}",
                f"ffmpeg executable: {config.ffmpeg_executable}",
            ]
        )
    )

    st.subheader("Dependency Check")
    for item in dependency_status:
        label = "OK" if item.available else "Missing"
        st.write(f"- {item.name}: {label} ({item.details})")

    st.subheader("Upload Through Final Report")
    uploaded_file = st.file_uploader(
        "Choose an audio or video recording",
        type=[
            "mp3",
            "wav",
            "m4a",
            "aac",
            "flac",
            "ogg",
            "wma",
            "mp4",
            "mov",
            "mkv",
            "avi",
            "webm",
        ],
    )

    if uploaded_file is not None:
        st.write(f"Selected file: `{uploaded_file.name}`")
        if st.button("Run Local Pipeline Slice", type="primary"):
            try:
                progress_bar = st.progress(0, text="Preparing local pipeline...")
                progress_log = st.empty()
                progress_messages: list[str] = []

                def log_progress(message: str, fraction: float | None = None) -> None:
                    progress_messages.append(message)
                    progress_log.markdown("\n".join(f"- {entry}" for entry in progress_messages))
                    if fraction is not None:
                        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

                with st.status("Running upload, normalization, transcription, chunk summarization, and final report generation...", expanded=True) as status:
                    st.write("Saving uploaded media into the local temp workspace.")
                    log_progress("Saving uploaded media into the local temp workspace.", 0.08)
                    saved_upload = save_uploaded_media(
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                    )

                    st.write("Converting media into mono 16 kHz WAV for transcription.")
                    log_progress("Converting media into mono 16 kHz WAV for transcription.", 0.18)
                    normalized_audio = normalize_media_to_audio(
                        source_path=saved_upload.saved_path,
                        ffmpeg_executable=config.ffmpeg_executable,
                    )
                    st.write("Transcribing normalized audio locally with faster-whisper.")
                    log_progress("Transcribing normalized audio locally with faster-whisper.", 0.32)
                    transcript = transcribe_audio(
                        audio_path=normalized_audio.output_path,
                        model_size=config.whisper_model_size,
                        device=config.whisper_device,
                        compute_type=config.whisper_compute_type,
                    )
                    st.write("Splitting transcript into deterministic chunks for later summarization.")
                    log_progress("Splitting transcript into deterministic chunks for later summarization.", 0.46)
                    transcript_chunks = chunk_transcript_text(
                        transcript.text,
                        max_chars=config.transcript_chunk_chars,
                    )

                    def on_chunk_progress(current_chunk: int, total: int) -> None:
                        chunk_fraction = 0.46 + (current_chunk / max(total, 1)) * 0.34
                        message = f"Summarizing chunk {current_chunk} of {total} with Ollama."
                        log_progress(message, chunk_fraction)

                    st.write("Summarizing transcript chunks locally with Ollama.")
                    log_progress(f"Preparing to summarize {len(transcript_chunks)} transcript chunks with Ollama.", 0.5)
                    chunk_summaries = summarize_transcript_chunks(
                        chunks=transcript_chunks,
                        ollama_model=config.ollama_model,
                        context_length=config.ollama_context_length,
                        output_stem=transcript.transcript_path.stem,
                        progress_callback=on_chunk_progress,
                    )
                    st.write("Assembling the final comprehensive bullet-point report with Gemma analysis at the end.")

                    def on_final_report_progress(message: str) -> None:
                        log_progress(message, 0.86)

                    log_progress("Assembling the final comprehensive bullet-point report with Gemma analysis at the end.", 0.84)
                    final_report = generate_final_report(
                        chunk_summaries_markdown=chunk_summaries.combined_markdown,
                        ollama_model=config.ollama_model,
                        context_length=config.ollama_context_length,
                        output_stem=transcript.transcript_path.stem,
                        progress_callback=on_final_report_progress,
                    )
                    log_progress("Final report generated successfully.", 1.0)
                    status.update(label="Final report generation complete", state="complete")

                st.success("Upload processed into a full local meeting report.")
                st.code(
                    "\n".join(
                        [
                            f"Upload path: {saved_upload.saved_path}",
                            f"Normalized audio path: {normalized_audio.output_path}",
                            f"Transcript path: {transcript.transcript_path}",
                            f"Sample rate: {normalized_audio.sample_rate}",
                            f"Channels: {normalized_audio.channels}",
                            f"Detected language: {transcript.language or 'unknown'}",
                            f"Transcript segments: {transcript.segment_count}",
                            f"Transcript chunks: {len(transcript_chunks)}",
                            f"Chunk summaries path: {chunk_summaries.output_path}",
                            f"Final report path: {final_report.output_path}",
                        ]
                    )
                )
                st.subheader("Transcript Preview")
                st.text_area(
                    "Transcript text",
                    value=transcript.text,
                    height=300,
                )
                st.subheader("Chunk Preview")
                if transcript_chunks:
                    for chunk in transcript_chunks[:3]:
                        st.caption(f"Chunk {chunk.index} - {chunk.char_count} chars")
                        st.text_area(
                            f"Chunk {chunk.index}",
                            value=chunk.text,
                            height=150,
                            key=f"chunk-preview-{chunk.index}",
                        )
                    if len(transcript_chunks) > 3:
                        st.caption(f"{len(transcript_chunks) - 3} additional chunks not shown in preview.")
                else:
                    st.write("No chunks were created from the transcript.")
                st.subheader("Chunk Summary Preview")
                for summary in chunk_summaries.summaries[:2]:
                    st.caption(f"Chunk {summary.chunk_index} summary")
                    st.text_area(
                        f"Chunk {summary.chunk_index} summary markdown",
                        value=summary.summary_markdown,
                        height=220,
                        key=f"chunk-summary-{summary.chunk_index}",
                    )
                if len(chunk_summaries.summaries) > 2:
                    st.caption(
                        f"{len(chunk_summaries.summaries) - 2} additional chunk summaries saved to "
                        f"`{chunk_summaries.output_path}`."
                    )
                st.subheader("Final Report Preview")
                st.markdown(final_report.markdown)
                st.download_button(
                    "Download Markdown Report",
                    data=final_report.markdown,
                    file_name=final_report.output_path.name,
                    mime="text/markdown",
                )
            except UnsupportedMediaError as exc:
                st.error(str(exc))
            except MediaNormalizationError as exc:
                st.error(f"Audio normalization failed: {exc}")
            except TranscriptionError as exc:
                st.error(f"Transcription failed: {exc}")
            except SummarizationError as exc:
                st.error(f"Chunk summarization failed: {exc}")
            except ReportGenerationError as exc:
                st.error(f"Final report generation failed: {exc}")


if __name__ == "__main__":
    main()
