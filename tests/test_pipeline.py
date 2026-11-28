"""
CommentaryToPodcast — Automated Unit & Integration Test Suite
Run with: pytest tests/ -v

Tests are fully mocked and do not call external APIs, download YouTube videos,
or require a GPU. They run fast (< 15s) on Windows CPU.
"""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure project root is on sys.path regardless of where pytest is invoked
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ──────────────────────────────────────────────────────────────────
# 0. Imports from pipeline — catch ImportError early with a clear msg
# ──────────────────────────────────────────────────────────────────
try:
    from pipeline import (
        format_timestamp,
        split_audio_into_chunks,
        transcribe_audio,
        generate_podcast_script,
        count_script_words,
        enforce_word_count_guardrail,
        stitch_podcast_audio,
        synthesize_dialogue_turns,
    )
except ImportError as exc:
    pytest.exit(f"Cannot import pipeline.py: {exc}\nMake sure you run pytest from the project root with the venv active.", returncode=1)


# ==================================================================
# 1. TRANSCRIPT FORMATTING — format_timestamp()
# ==================================================================

class TestFormatTimestamp:
    """Unit tests for the [HH:MM:SS] and [MM:SS] timestamp formatter."""

    def test_zero_seconds(self):
        assert format_timestamp(0.0) == "[00:00]"

    def test_thirty_seconds(self):
        assert format_timestamp(30.0) == "[00:30]"

    def test_exactly_one_minute(self):
        assert format_timestamp(60.0) == "[01:00]"

    def test_one_hour_mark(self):
        # 1 hour, 15 min, 30 sec -> [01:15:30]
        assert format_timestamp(4530.0) == "[01:15:30]"

    def test_four_hour_mark(self):
        # 4 hours -> [04:00:00]
        assert format_timestamp(14400.0) == "[04:00:00]"

    def test_force_hours_flag(self):
        # Even for under an hour, force_hours=True outputs [00:MM:SS]
        assert format_timestamp(65.0, force_hours=True) == "[00:01:05]"
        assert format_timestamp(0.0, force_hours=True) == "[00:00:00]"

    def test_float_truncation(self):
        # Fractional seconds should be truncated, not rounded
        assert format_timestamp(59.99) == "[00:59]"

    def test_common_game_timestamp(self):
        # 2 minutes and 45 seconds
        assert format_timestamp(165.0) == "[02:45]"

    def test_bracket_format(self):
        result = format_timestamp(90.0)
        assert result.startswith("[") and result.endswith("]"), \
            "Timestamp must be wrapped in square brackets"

    @pytest.mark.parametrize("seconds,expected", [
        (0,     "[00:00]"),
        (5,     "[00:05]"),
        (59,    "[00:59]"),
        (61,    "[01:01]"),
        (600,   "[10:00]"),
        (3600,  "[01:00:00]"),
        (7200,  "[02:00:00]"),
        (14400, "[04:00:00]"),
    ])
    def test_parametrized_values(self, seconds, expected):
        assert format_timestamp(float(seconds)) == expected


# ==================================================================
# 2. JSON SCRIPT PARSING — generate_podcast_script() (fully mocked)
# ==================================================================

VALID_SCRIPT = [
    {"speaker": "Host1", "text": "What a finish, I cannot believe that!"},
    {"speaker": "Host2", "text": "That comeback was absolutely surgical, Andrew."},
    {"speaker": "Host1", "text": "Three goals in nine minutes. Unreal."},
]

class TestGeminiScriptParsing:
    """Tests Gemini response parsing via generate_podcast_script with mocked SDK."""

    def _make_mock_response(self, raw_text: str):
        """Helper: create a minimal mock of a Gemini response object."""
        resp = MagicMock()
        resp.text = raw_text
        return resp

    def _patch_genai(self, raw_text: str):
        """Context manager that patches google.genai and returns a configured mock client."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = self._make_mock_response(raw_text)

        patcher = patch("pipeline.genai" if hasattr(sys.modules.get("pipeline"), "genai") else "google.genai.Client")
        return mock_client, patcher

    def _run_with_mock(self, raw_text: str) -> list:
        """Run generate_podcast_script with a mocked Gemini client."""
        mock_response = self._make_mock_response(raw_text)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch("google.genai.Client", return_value=mock_client):
            result = generate_podcast_script(
                transcript="[00:10] Player scores!\n[00:45] Incredible finish.",
                api_key="fake-test-key-123456789",
            )
        return result

    # ── 2a. Valid bare JSON ──────────────────────────────────────
    def test_valid_bare_json(self):
        raw = json.dumps(VALID_SCRIPT)
        turns = self._run_with_mock(raw)
        assert len(turns) == 3
        assert turns[0]["speaker"] == "Host1"
        assert turns[1]["speaker"] == "Host2"
        assert "comeback" in turns[1]["text"]

    # ── 2b. JSON wrapped in markdown code fence ──────────────────
    def test_markdown_wrapped_json(self):
        raw = "```json\n" + json.dumps(VALID_SCRIPT) + "\n```"
        turns = self._run_with_mock(raw)
        assert len(turns) == 3, "Markdown code-fence stripping should work"

    # ── 2c. JSON wrapped in plain ``` fence ─────────────────────
    def test_plain_fence_wrapped_json(self):
        raw = "```\n" + json.dumps(VALID_SCRIPT) + "\n```"
        turns = self._run_with_mock(raw)
        assert len(turns) == 3, "Plain ``` fence stripping should work"

    # ── 2d. Malformed JSON → raises ValueError ───────────────────
    def test_malformed_json_raises_value_error(self):
        raw = "{ this is NOT valid json }"
        with pytest.raises(ValueError, match="valid JSON"):
            self._run_with_mock(raw)

    # ── 2e. Empty JSON array → raises ValueError ─────────────────
    def test_empty_array_raises_value_error(self):
        raw = "[]"
        with pytest.raises(ValueError, match="no valid dialogue turns"):
            self._run_with_mock(raw)

    # ── 2f. Unknown speaker labels are normalised ────────────────
    def test_unknown_speaker_normalised(self):
        script_with_bad_speakers = [
            {"speaker": "Host_A",  "text": "Big play!"},
            {"speaker": "Person2", "text": "No doubt!"},
        ]
        raw = json.dumps(script_with_bad_speakers)
        turns = self._run_with_mock(raw)
        # All normalised speakers must be Host1 or Host2
        for t in turns:
            assert t["speaker"] in ("Host1", "Host2"), \
                f"Unexpected speaker: {t['speaker']}"

    # ── 2g. Missing API key → raises ValueError immediately ──────
    def test_missing_api_key_raises(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with pytest.raises(ValueError, match="GEMINI_API_KEY"):
                generate_podcast_script(
                    transcript="Some transcript.",
                    api_key="",
                )

    # ── 2h. Placeholder key → raises ValueError ──────────────────
    def test_placeholder_api_key_raises(self):
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            generate_podcast_script(
                transcript="Some transcript.",
                api_key="your_gemini_api_key_here",
            )

    # ── 2i. Script output has only allowed speaker values ────────
    def test_script_has_valid_speakers(self):
        raw = json.dumps(VALID_SCRIPT)
        turns = self._run_with_mock(raw)
        for turn in turns:
            assert turn["speaker"] in ("Host1", "Host2")

    # ── 2j. Each turn has a non-empty text field ─────────────────
    def test_script_turns_have_non_empty_text(self):
        raw = json.dumps(VALID_SCRIPT)
        turns = self._run_with_mock(raw)
        for turn in turns:
            assert turn["text"].strip() != "", "Turn text must not be empty"


# ==================================================================
# 2b. AUDIO CHUNKING — split_audio_into_chunks & transcribe_audio
# ==================================================================

class TestAudioChunking:
    """Unit tests for FFmpeg 15-minute chunk splitting and chunked transcription."""

    def test_split_audio_into_chunks_invokes_ffmpeg(self, tmp_path):
        """Verifies split_audio_into_chunks calls FFmpeg with segment_time=900, 16kHz, mono."""
        dummy_audio = tmp_path / "long_match.mp3"
        dummy_audio.write_bytes(b"dummy")
        chunk_dir = tmp_path / "chunks"

        fake_chunk0 = chunk_dir / "chunk_000.wav"
        fake_chunk1 = chunk_dir / "chunk_001.wav"

        def _fake_run(cmd, capture_output=True, text=True):
            chunk_dir.mkdir(parents=True, exist_ok=True)
            fake_chunk0.write_bytes(b"chunk0")
            fake_chunk1.write_bytes(b"chunk1")
            res = MagicMock()
            res.returncode = 0
            return res

        with patch("pipeline.ensure_ffmpeg"), \
             patch("subprocess.run", side_effect=_fake_run) as mock_run:
            chunks = split_audio_into_chunks(dummy_audio, chunk_dir, segment_time=900)

        assert len(chunks) == 2
        assert mock_run.called
        cmd_args = mock_run.call_args[0][0]
        assert "-segment_time" in cmd_args and "900" in cmd_args
        assert "-ar" in cmd_args and "16000" in cmd_args
        assert "-ac" in cmd_args and "1" in cmd_args

    def test_transcribe_audio_sequential_chunks_and_offsets(self, tmp_path):
        """Verifies transcribe_audio transcribes each chunk with vad_filter=True, offsets timestamps, and deletes chunks."""
        dummy_audio = tmp_path / "match.mp3"
        dummy_audio.write_bytes(b"dummy")

        chunk0 = tmp_path / "chunk_000.wav"
        chunk1 = tmp_path / "chunk_001.wav"
        chunk0.write_bytes(b"c0")
        chunk1.write_bytes(b"c1")

        mock_seg0 = SimpleNamespace(start=10.0, end=15.0, text="Goal in first chunk!")
        mock_seg1 = SimpleNamespace(start=30.0, end=35.0, text="Foul in second chunk!")

        mock_whisper_instance = MagicMock()
        mock_whisper_instance.transcribe.side_effect = [
            ([mock_seg0], {}),
            ([mock_seg1], {}),
        ]

        with patch("pipeline.split_audio_into_chunks", return_value=[chunk0, chunk1]), \
             patch("pipeline.ensure_ffmpeg"), \
             patch("faster_whisper.WhisperModel", return_value=mock_whisper_instance):
            result = transcribe_audio(dummy_audio, model_size="base", segment_time=900)

        # vad_filter=True must have been used
        assert mock_whisper_instance.transcribe.call_count == 2
        for call in mock_whisper_instance.transcribe.call_args_list:
            assert call.kwargs.get("vad_filter") is True

        # chunk 0 (offset 0s, 10.0s -> [00:00:10])
        assert "[00:00:10] Goal in first chunk!" in result
        # chunk 1 (offset 900s, 30.0s -> 930s -> 15 min 30s -> [00:15:30])
        assert "[00:15:30] Foul in second chunk!" in result

        # Chunks must have been deleted
        assert not chunk0.exists(), "Chunk 0 must be deleted after transcription"
        assert not chunk1.exists(), "Chunk 1 must be deleted after transcription"


# ==================================================================
# 2c. DURATION GUARDRAIL — enforce_word_count_guardrail
# ==================================================================

class TestWordCountGuardrail:
    """Unit tests for script duration cap and hard word-count guardrail."""

    def test_count_script_words(self):
        script = [
            {"speaker": "Host1", "text": "Hello world from host one."},
            {"speaker": "Host2", "text": "And greetings from host two as well."},
        ]
        assert count_script_words(script) == 12

    def test_guardrail_within_limit_unchanged(self):
        script = [
            {"speaker": "Host1", "text": "Short discussion about the match."},
            {"speaker": "Host2", "text": "Indeed, good game."},
        ]
        result = enforce_word_count_guardrail(script, max_words=2600)
        assert result == script
        assert len(result) == 2

    def test_guardrail_truncates_when_exceeding_max_words(self):
        # Generate 60 turns of 50 words each = 3,000 words (> 2,600)
        script = []
        for i in range(60):
            spk = "Host1" if i % 2 == 0 else "Host2"
            script.append({"speaker": spk, "text": f"Word turn number {i} " + " ".join(["play"] * 46)})

        assert count_script_words(script) >= 3000

        capped = enforce_word_count_guardrail(script, max_words=2600)
        total_words = count_script_words(capped)

        assert total_words <= 2600, f"Total words {total_words} must not exceed 2600"
        assert len(capped) < len(script), "Script should be truncated"
        # Must end with closing turn
        assert "wrap" in capped[-1]["text"].lower()

    def test_gemini_applies_word_count_guardrail(self):
        # When Gemini mock returns >2600 words, generate_podcast_script still enforces guardrail
        oversized_script = []
        for i in range(60):
            spk = "Host1" if i % 2 == 0 else "Host2"
            oversized_script.append({"speaker": spk, "text": f"Dialogue segment {i} " + " ".join(["action"] * 46)})

        mock_resp = MagicMock()
        mock_resp.text = json.dumps(oversized_script)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_resp

        with patch("google.genai.Client", return_value=mock_client):
            turns = generate_podcast_script("Commentary transcript", api_key="fake-test-key")

        assert count_script_words(turns) <= 2600


# ==================================================================
# 3. AUDIO STITCHING — stitch_podcast_audio() with real pydub
# ==================================================================

class TestAudioStitching:
    """Integration tests for pydub stitching — no external calls needed."""

    @pytest.fixture(autouse=True)
    def skip_if_no_ffmpeg(self):
        """Auto-discover FFmpeg and verify availability."""
        from pipeline import check_ffmpeg
        if not check_ffmpeg():
            pytest.skip("FFmpeg not in PATH — skipping audio stitching tests")

    @pytest.fixture
    def tmp_audio_dir(self, tmp_path):
        return tmp_path

    def _make_silent_mp3(self, path: Path, duration_ms: int = 500) -> Path:
        """Generate a tiny silent AudioSegment and export as MP3."""
        from pydub import AudioSegment
        seg = AudioSegment.silent(duration=duration_ms)
        seg.export(str(path), format="mp3")
        return path

    def test_two_clips_stitched_successfully(self, tmp_audio_dir):
        """Two clips → one output file, non-zero size."""
        clip1 = self._make_silent_mp3(tmp_audio_dir / "clip_000_Host1.mp3", 400)
        clip2 = self._make_silent_mp3(tmp_audio_dir / "clip_001_Host2.mp3", 400)
        output = tmp_audio_dir / "podcast_test.mp3"

        result = stitch_podcast_audio([clip1, clip2], output, pause_ms=250)

        assert result.exists(), "Output MP3 file must exist after stitching"
        assert result.stat().st_size > 0, "Output MP3 must be non-empty"

    def test_output_longer_than_sum_of_clips(self, tmp_audio_dir):
        """With 250ms pause the stitched audio should be longer than individual clips alone."""
        from pydub import AudioSegment

        clip1 = self._make_silent_mp3(tmp_audio_dir / "clip_a.mp3", 500)
        clip2 = self._make_silent_mp3(tmp_audio_dir / "clip_b.mp3", 500)
        output = tmp_audio_dir / "podcast_dur.mp3"

        stitch_podcast_audio([clip1, clip2], output, pause_ms=250)

        combined = AudioSegment.from_mp3(str(output))
        # 500 + 250 pause + 500 = 1250ms (allow encoding tolerance of ±100ms)
        assert combined.duration_seconds * 1000 >= 1150, \
            f"Duration {combined.duration_seconds*1000:.0f}ms shorter than expected 1250ms"

    def test_temp_clips_deleted_after_stitch(self, tmp_audio_dir):
        """Input clip files must be cleaned up after stitching."""
        clip1 = self._make_silent_mp3(tmp_audio_dir / "clip_del_0.mp3")
        clip2 = self._make_silent_mp3(tmp_audio_dir / "clip_del_1.mp3")
        output = tmp_audio_dir / "podcast_cleanup.mp3"

        stitch_podcast_audio([clip1, clip2], output, pause_ms=250)

        assert not clip1.exists(), "Clip 1 should be cleaned up after stitching"
        assert not clip2.exists(), "Clip 2 should be cleaned up after stitching"

    def test_output_parent_dir_created(self, tmp_audio_dir):
        """Output directory is created if it doesn't exist yet."""
        from pydub import AudioSegment
        clip = self._make_silent_mp3(tmp_audio_dir / "single.mp3")
        nested_output = tmp_audio_dir / "nested" / "deep" / "podcast.mp3"

        stitch_podcast_audio([clip], nested_output, pause_ms=0)

        assert nested_output.exists()

    def test_single_clip_no_pause(self, tmp_audio_dir):
        """A single clip with pause_ms=0 should still produce a valid MP3."""
        clip = self._make_silent_mp3(tmp_audio_dir / "solo.mp3", 300)
        output = tmp_audio_dir / "solo_out.mp3"
        stitch_podcast_audio([clip], output, pause_ms=0)
        assert output.exists() and output.stat().st_size > 0


# ==================================================================
# 4. FASTAPI ENDPOINTS — TestClient (in-process, no uvicorn needed)
# ==================================================================

class TestFastAPIEndpoints:
    """
    Integration tests for FastAPI routes.
    Uses httpx TestClient — no live server or network calls.
    """

    @pytest.fixture
    def client(self):
        """
        Import the FastAPI app and create a TestClient.
        Patch check_ffmpeg so the app doesn't fail if FFmpeg is absent.
        """
        # Ensure env key is present so the app doesn't warn at import time
        os.environ.setdefault("GEMINI_API_KEY", "test-key-for-unit-tests-00000000")
        with patch("main.check_ffmpeg", return_value=True):
            from fastapi.testclient import TestClient
            import main as app_module
            yield TestClient(app_module.app)

    # ── 4a. Home page returns 200 ────────────────────────────────
    def test_home_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"

    # ── 4b. Home page contains expected HTML landmarks ───────────
    def test_home_contains_key_html(self, client):
        resp = client.get("/")
        body = resp.text
        assert "Sports Podcast" in body, "Page must contain 'Sports Podcast'"
        assert "GENERATE" in body.upper(), "Page must contain the generate button text"

    # ── 4c. Health endpoint returns expected keys ────────────────
    def test_health_endpoint(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "ffmpeg_available" in data
        assert "gemini_key_configured" in data
        assert "status" in data

    # ── 4d. POST /api/process with no body → 422 Unprocessable ──
    def test_process_empty_body_returns_422(self, client):
        with patch("main.check_ffmpeg", return_value=True):
            resp = client.post("/api/process", data={})
        assert resp.status_code in (400, 422), \
            f"Empty POST should return 400 or 422, got {resp.status_code}"

    # ── 4e. POST /api/process with no key → 400 ─────────────────
    def test_process_missing_api_key_returns_400(self, client):
        with patch("main.check_ffmpeg", return_value=True), \
             patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            resp = client.post("/api/process", data={
                "youtube_url": "https://www.youtube.com/watch?v=test123",
                "gemini_api_key": "",
            })
        assert resp.status_code == 400, \
            f"Missing API key should return 400, got {resp.status_code}"
        assert "Gemini" in resp.json().get("detail", "")

    # ── 4f. POST with missing FFmpeg → 400 ──────────────────────
    def test_process_missing_ffmpeg_returns_400(self, client):
        with patch("main.check_ffmpeg", return_value=False):
            resp = client.post("/api/process", data={
                "youtube_url": "https://www.youtube.com/watch?v=abc",
                "gemini_api_key": "some-real-key-00000000000",
            })
        assert resp.status_code == 400
        detail = resp.json().get("detail", "")
        assert "FFmpeg" in detail or "ffmpeg" in detail.lower()

    # ── 4g. Stream endpoint for unknown job_id → 404 ────────────
    def test_stream_unknown_job_returns_404(self, client):
        resp = client.get("/api/stream/nonexistent-job-id-999")
        assert resp.status_code == 404

    # ── 4h. Download endpoint for unknown file → 404 ────────────
    def test_download_unknown_file_returns_404(self, client):
        resp = client.get("/api/download/does_not_exist_at_all.mp3")
        assert resp.status_code == 404

    # ── 4i. POST valid request queues a job (mocked pipeline) ────
    def test_process_valid_request_starts_job(self, client):
        async def _fake_pipeline(*args, **kwargs):
            return {"job_id": "mocked", "filename": "podcast_mocked.mp3"}

        with patch("main.check_ffmpeg", return_value=True), \
             patch("main.execute_pipeline", side_effect=_fake_pipeline):
            resp = client.post("/api/process", data={
                "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "gemini_api_key": "TEST_MOCK_API_KEY_VALID_LENGTH_12345",
            })
        # Should start the job and return job_id
        assert resp.status_code == 200
        body = resp.json()
        assert "job_id" in body
        assert body.get("status") == "started"


# ==================================================================
# 5. EDGE-TTS VOICE SYNTHESIS — synthesize_dialogue_turns() (mocked)
# ==================================================================

class TestEdgeTTSSynthesis:
    """Unit tests for TTS synthesis with mocked edge_tts.Communicate."""

    @pytest.fixture
    def sample_turns(self):
        return [
            {"speaker": "Host1", "text": "What an incredible match!"},
            {"speaker": "Host2", "text": "I know right, stunning finish."},
            {"speaker": "Host1", "text": "Let's break down that final play."},
        ]

    def test_correct_number_of_clips_created(self, sample_turns, tmp_path):
        """synthesize_dialogue_turns should produce one clip per dialogue turn."""
        async def run():
            mock_comm = MagicMock()
            mock_comm.save = AsyncMock()

            with patch("edge_tts.Communicate", return_value=mock_comm):
                paths = await synthesize_dialogue_turns(
                    script_turns=sample_turns,
                    output_dir=tmp_path / "clips",
                    host1_voice="en-US-AndrewNeural",
                    host2_voice="en-US-EmmaNeural",
                )
            return paths

        paths = asyncio.run(run())
        assert len(paths) == len(sample_turns), \
            "Must produce exactly one audio path per dialogue turn"

    def test_host1_uses_host1_voice(self, tmp_path):
        """Host1 turns must be synthesised with the Host1 voice."""
        async def run():
            captured_voices = []

            class CapturingCommunicate:
                def __init__(self, text, voice):
                    captured_voices.append(voice)
                    self._mock = MagicMock()
                    self._mock.save = AsyncMock()

                async def save(self, path):
                    pass

            with patch("edge_tts.Communicate", side_effect=CapturingCommunicate):
                await synthesize_dialogue_turns(
                    script_turns=[
                        {"speaker": "Host1", "text": "Host one line."},
                        {"speaker": "Host2", "text": "Host two line."},
                    ],
                    output_dir=tmp_path / "clips2",
                    host1_voice="en-US-AndrewNeural",
                    host2_voice="en-US-EmmaNeural",
                )
            return captured_voices

        voices = asyncio.run(run())
        assert voices[0] == "en-US-AndrewNeural", "Host1 must use AndrewNeural"
        assert voices[1] == "en-US-EmmaNeural",   "Host2 must use EmmaNeural"

    def test_progress_callback_called(self, sample_turns, tmp_path):
        """Progress callback must be invoked for each synthesized line."""
        async def run():
            calls = []

            async def on_progress(current, total):
                calls.append((current, total))

            mock_comm = MagicMock()
            mock_comm.save = AsyncMock()

            with patch("edge_tts.Communicate", return_value=mock_comm):
                await synthesize_dialogue_turns(
                    script_turns=sample_turns,
                    output_dir=tmp_path / "clips3",
                    progress_callback=on_progress,
                )
            return calls

        calls = asyncio.run(run())
        assert len(calls) == len(sample_turns)
        # Last callback must report full completion
        assert calls[-1] == (len(sample_turns), len(sample_turns))
