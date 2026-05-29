from pathlib import Path

from app.services.pipeline import (
    chunk_transcript_text,
    ChunkSummariesResult,
    FinalReportResult,
    MediaNormalizationError,
    MeetingReport,
    ReportGenerationError,
    TranscriptChunk,
    SummarizationError,
    TranscriptionError,
    UnsupportedMediaError,
    build_markdown_report,
    generate_final_report,
    normalize_media_to_audio,
    save_uploaded_media,
    summarize_transcript_chunks,
    transcribe_audio,
)


def test_build_markdown_report_includes_all_sections():
    report = MeetingReport(
        executive_summary=["Summary point"],
        key_discussion_points=["Discussion point"],
        action_items=["Action point"],
        decisions_made=["Decision point"],
        unresolved_questions=["Question point"],
        analysis=["Analysis point"],
    )

    markdown = build_markdown_report(report)

    assert "## Executive Summary" in markdown
    assert "## Key Discussion Points" in markdown
    assert "## Action Items" in markdown
    assert "## Decisions Made" in markdown
    assert "## Unresolved Questions" in markdown
    assert "## Analysis" in markdown
    assert "- Summary point" in markdown


def test_save_uploaded_media_writes_file(tmp_path: Path):
    saved = save_uploaded_media("Team Sync.MP4", b"media-bytes", uploads_dir=tmp_path)

    assert saved.original_filename == "Team Sync.MP4"
    assert saved.extension == ".mp4"
    assert saved.size_bytes == len(b"media-bytes")
    assert saved.saved_path.exists()
    assert saved.saved_path.parent == tmp_path
    assert saved.saved_path.read_bytes() == b"media-bytes"
    assert "Team_Sync" in saved.saved_path.name


def test_save_uploaded_media_rejects_unsupported_extension(tmp_path: Path):
    try:
        save_uploaded_media("notes.txt", b"not-media", uploads_dir=tmp_path)
    except UnsupportedMediaError as exc:
        assert "Unsupported file type" in str(exc)
    else:
        raise AssertionError("Expected UnsupportedMediaError for unsupported upload")


def test_normalize_media_to_audio_runs_expected_ffmpeg_command(monkeypatch, tmp_path: Path):
    source_path = tmp_path / "meeting.mp4"
    source_path.write_bytes(b"video")
    captured: dict[str, object] = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(command, capture_output, text, encoding, errors, check):
        captured["command"] = command
        output_path = Path(command[-1])
        output_path.write_bytes(b"wav")
        return Result()

    monkeypatch.setattr("app.services.pipeline.subprocess.run", fake_run)

    normalized = normalize_media_to_audio(
        source_path=source_path,
        ffmpeg_executable="ffmpeg",
        audio_dir=tmp_path / "audio",
    )

    assert normalized.output_path.exists()
    assert normalized.output_path.suffix == ".wav"
    assert normalized.sample_rate == 16000
    assert normalized.channels == 1
    assert captured["command"] == [
        "ffmpeg",
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(normalized.output_path),
    ]


def test_normalize_media_to_audio_raises_on_ffmpeg_failure(monkeypatch, tmp_path: Path):
    source_path = tmp_path / "meeting.mp3"
    source_path.write_bytes(b"audio")

    class Result:
        returncode = 1
        stderr = "ffmpeg decode error"

    def fake_run(command, capture_output, text, encoding, errors, check):
        return Result()

    monkeypatch.setattr("app.services.pipeline.subprocess.run", fake_run)

    try:
        normalize_media_to_audio(
            source_path=source_path,
            ffmpeg_executable="ffmpeg",
            audio_dir=tmp_path / "audio",
        )
    except MediaNormalizationError as exc:
        assert "ffmpeg decode error" in str(exc)
    else:
        raise AssertionError("Expected MediaNormalizationError when ffmpeg fails")


def test_transcribe_audio_writes_transcript_file(monkeypatch, tmp_path: Path):
    audio_path = tmp_path / "meeting_normalized.wav"
    audio_path.write_bytes(b"wav")

    class FakeSegment:
        def __init__(self, text: str):
            self.text = text

    class FakeInfo:
        language = "en"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str):
            self.model_size = model_size
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, source: str, vad_filter: bool):
            assert source == str(audio_path)
            assert vad_filter is True
            return [FakeSegment("Hello team."), FakeSegment("We approved the launch.")], FakeInfo()

    monkeypatch.setattr("app.services.pipeline._load_whisper_model_class", lambda: FakeWhisperModel)

    transcript = transcribe_audio(
        audio_path=audio_path,
        model_size="base",
        transcripts_dir=tmp_path / "transcripts",
        device="cpu",
        compute_type="int8",
    )

    assert transcript.language == "en"
    assert transcript.segment_count == 2
    assert transcript.text == "Hello team.\nWe approved the launch."
    assert transcript.transcript_path.exists()
    assert transcript.transcript_path.read_text(encoding="utf-8") == transcript.text


def test_transcribe_audio_raises_on_empty_transcript(monkeypatch, tmp_path: Path):
    audio_path = tmp_path / "meeting_normalized.wav"
    audio_path.write_bytes(b"wav")

    class FakeSegment:
        def __init__(self, text: str):
            self.text = text

    class FakeInfo:
        language = "en"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str):
            pass

        def transcribe(self, source: str, vad_filter: bool):
            return [FakeSegment("   ")], FakeInfo()

    monkeypatch.setattr("app.services.pipeline._load_whisper_model_class", lambda: FakeWhisperModel)

    try:
        transcribe_audio(
            audio_path=audio_path,
            model_size="base",
            transcripts_dir=tmp_path / "transcripts",
        )
    except TranscriptionError as exc:
        assert "produced no transcript text" in str(exc)
    else:
        raise AssertionError("Expected TranscriptionError for empty transcript output")


def test_chunk_transcript_text_groups_paragraphs_without_exceeding_limit():
    transcript = (
        "Paragraph one keeps context together.\n\n"
        "Paragraph two also belongs nearby.\n\n"
        "Paragraph three should roll into another chunk."
    )

    chunks = chunk_transcript_text(transcript, max_chars=90)

    assert [chunk.index for chunk in chunks] == [1, 2]
    assert all(chunk.char_count <= 90 for chunk in chunks)
    assert "Paragraph one" in chunks[0].text
    assert "Paragraph two" in chunks[0].text
    assert "Paragraph three" in chunks[1].text


def test_chunk_transcript_text_splits_oversized_block_by_words():
    transcript = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"

    chunks = chunk_transcript_text(transcript, max_chars=20)

    assert len(chunks) > 1
    assert all(isinstance(chunk, TranscriptChunk) for chunk in chunks)
    assert all(chunk.char_count <= 20 for chunk in chunks)
    rebuilt = " ".join(chunk.text for chunk in chunks)
    assert rebuilt == transcript


def test_chunk_transcript_text_returns_empty_list_for_blank_input():
    assert chunk_transcript_text("   \n\n ", max_chars=100) == []


def test_chunk_transcript_text_rejects_non_positive_limit():
    try:
        chunk_transcript_text("Some transcript", max_chars=0)
    except ValueError as exc:
        assert "greater than zero" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-positive chunk size")


def test_summarize_transcript_chunks_runs_ollama_and_writes_output(monkeypatch, tmp_path: Path):
    chunks = [
        TranscriptChunk(index=1, text="First chunk text", char_count=16),
        TranscriptChunk(index=2, text="Second chunk text", char_count=17),
    ]
    calls: list[tuple[str, str, int]] = []
    prompts: list[str] = []
    progress_updates: list[tuple[int, int]] = []

    def fake_generate(prompt: str, ollama_model: str, context_length: int) -> str:
        prompts.append(prompt)
        calls.append((prompt, ollama_model, context_length))
        return f"## Key Discussion Points\n- Output for call {len(calls)}\n\n## Action Items\n- Action"

    monkeypatch.setattr("app.services.pipeline._generate_with_ollama", fake_generate)

    result = summarize_transcript_chunks(
        chunks=chunks,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
        context_length=8192,
        output_stem="meeting_normalized",
        reports_dir=tmp_path,
        progress_callback=lambda current, total: progress_updates.append((current, total)),
    )

    assert isinstance(result, ChunkSummariesResult)
    assert len(result.summaries) == 2
    assert result.output_path.exists()
    assert len(calls) == 2
    assert all(call[1] == "qwen3-vl:8b-instruct-q4_K_M" for call in calls)
    assert all(call[2] == 8192 for call in calls)
    assert "Transcript chunk 1" in prompts[0]
    assert "First chunk text" in prompts[0]
    assert "Transcript chunk 2" in prompts[1]
    assert "## Chunk 1" in result.combined_markdown
    assert "## Chunk 2" in result.combined_markdown
    assert progress_updates == [(1, 2), (2, 2)]


def test_summarize_transcript_chunks_raises_on_ollama_failure(monkeypatch, tmp_path: Path):
    chunks = [TranscriptChunk(index=1, text="Chunk text", char_count=10)]

    def fake_generate(prompt: str, ollama_model: str, context_length: int) -> str:
        raise SummarizationError("model load failed")

    monkeypatch.setattr("app.services.pipeline._generate_with_ollama", fake_generate)

    try:
        summarize_transcript_chunks(
            chunks=chunks,
            ollama_model="qwen3-vl:8b-instruct-q4_K_M",
            context_length=8192,
            output_stem="meeting_normalized",
            reports_dir=tmp_path,
        )
    except SummarizationError as exc:
        assert "model load failed" in str(exc)
    else:
        raise AssertionError("Expected SummarizationError when Ollama fails")


def test_summarize_transcript_chunks_raises_on_empty_output(monkeypatch, tmp_path: Path):
    chunks = [TranscriptChunk(index=1, text="Chunk text", char_count=10)]

    monkeypatch.setattr("app.services.pipeline._generate_with_ollama", lambda prompt, ollama_model, context_length: "   ")

    try:
        summarize_transcript_chunks(
            chunks=chunks,
            ollama_model="qwen3-vl:8b-instruct-q4_K_M",
            context_length=8192,
            output_stem="meeting_normalized",
            reports_dir=tmp_path,
        )
    except SummarizationError as exc:
        assert "returned no output" in str(exc)
    else:
        raise AssertionError("Expected SummarizationError for empty Ollama output")


def test_generate_final_report_writes_markdown_with_required_sections(monkeypatch, tmp_path: Path):
    chunk_summaries_markdown = "# Chunk Summaries\n\n## Chunk 1\n- Detail one\n- Detail two"
    expected_markdown = "\n".join(
        [
            "## Executive Summary",
            "- Summary detail",
            "",
            "## Key Discussion Points",
            "- Discussion detail",
            "",
            "## Action Items",
            "- Action detail",
            "",
            "## Decisions Made",
            "- Decision detail",
            "",
            "## Unresolved Questions",
            "- Question detail",
            "",
            "## Analysis",
            "- Gemma thinks the meeting was directionally aligned but needs tighter ownership tracking.",
        ]
    )

    calls: list[tuple[str, str, int]] = []
    prompts: list[str] = []
    progress_messages: list[str] = []

    def fake_generate(prompt: str, ollama_model: str, context_length: int) -> str:
        calls.append((prompt, ollama_model, context_length))
        prompts.append(prompt)
        return expected_markdown

    monkeypatch.setattr("app.services.pipeline._generate_with_ollama", fake_generate)

    result = generate_final_report(
        chunk_summaries_markdown=chunk_summaries_markdown,
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
        context_length=8192,
        output_stem="meeting_normalized",
        reports_dir=tmp_path,
        progress_callback=progress_messages.append,
    )

    assert isinstance(result, FinalReportResult)
    assert result.output_path.exists()
    assert result.raw_output_path is not None
    assert result.raw_output_path.exists()
    assert result.markdown == expected_markdown
    assert len(calls) == 1
    assert calls[0][1] == "qwen3-vl:8b-instruct-q4_K_M"
    assert calls[0][2] == 8192
    assert "preserve details" in prompts[0]
    assert chunk_summaries_markdown in prompts[0]
    assert progress_messages == [
        "Preparing final report prompt.",
        "Requesting final report from Ollama.",
        "Validating final report structure.",
    ]


def test_generate_final_report_rejects_missing_required_heading(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "app.services.pipeline._generate_with_ollama",
        lambda prompt, ollama_model, context_length: "## Executive Summary\n- Only one section",
    )

    try:
        generate_final_report(
            chunk_summaries_markdown="# Chunk Summaries\n- Detail",
            ollama_model="qwen3-vl:8b-instruct-q4_K_M",
            context_length=8192,
            output_stem="meeting_normalized",
            reports_dir=tmp_path,
        )
    except ReportGenerationError as exc:
        assert "missing required heading" in str(exc)
    else:
        raise AssertionError("Expected ReportGenerationError for missing sections")


def test_generate_final_report_normalizes_heading_variants(monkeypatch, tmp_path: Path):
    variant_markdown = "\n".join(
        [
            "Executive Summary:",
            "- Summary detail",
            "",
            "**Key Discussion Points**",
            "- Discussion detail",
            "",
            "# Action Items",
            "- Action detail",
            "",
            "Decisions Made:",
            "- Decision detail",
            "",
            "## Unresolved Questions",
            "- Question detail",
            "",
            "Analysis:",
            "- Gemma thinks ownership should be clarified.",
        ]
    )

    monkeypatch.setattr(
        "app.services.pipeline._generate_with_ollama",
        lambda prompt, ollama_model, context_length: variant_markdown,
    )

    result = generate_final_report(
        chunk_summaries_markdown="# Chunk Summaries\n- Detail",
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
        context_length=8192,
        output_stem="meeting_normalized",
        reports_dir=tmp_path,
    )

    assert "## Executive Summary" in result.markdown
    assert "## Key Discussion Points" in result.markdown
    assert "## Action Items" in result.markdown
    assert "## Decisions Made" in result.markdown
    assert "## Unresolved Questions" in result.markdown
    assert "## Analysis" in result.markdown


def test_generate_final_report_normalizes_asterisk_bullets(monkeypatch, tmp_path: Path):
    asterisk_markdown = "\n".join(
        [
            "# Executive Summary",
            "* Summary detail",
            "",
            "# Key Discussion Points",
            "* Discussion detail",
            "",
            "# Action Items",
            "* Action detail",
            "",
            "# Decisions Made",
            "* Decision detail",
            "",
            "# Unresolved Questions",
            "* Question detail",
            "",
            "# Analysis",
            "* Gemma analysis detail",
        ]
    )

    monkeypatch.setattr(
        "app.services.pipeline._generate_with_ollama",
        lambda prompt, ollama_model, context_length: asterisk_markdown,
    )

    result = generate_final_report(
        chunk_summaries_markdown="# Chunk Summaries\n- Detail",
        ollama_model="qwen3-vl:8b-instruct-q4_K_M",
        context_length=8192,
        output_stem="meeting_normalized",
        reports_dir=tmp_path,
    )

    assert "* " not in result.markdown
    assert "- Summary detail" in result.markdown
    assert "- Action detail" in result.markdown
    assert "- Gemma analysis detail" in result.markdown


def test_clean_ollama_output_strips_thinking_trace():
    noisy_output = "\n".join(
        [
            "Thinking...",
            "Internal reasoning here",
            "...done thinking.",
            "## Key Discussion Points",
            "- Important detail",
        ]
    )

    from app.services.pipeline import _clean_ollama_output

    cleaned = _clean_ollama_output(noisy_output)

    assert cleaned == "## Key Discussion Points\n- Important detail"
