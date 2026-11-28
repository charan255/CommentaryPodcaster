"""
CommentaryToPodcast Pipeline Engine
Handles ingestion, transcription, script generation, TTS synthesis, and audio stitching.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("commentary_pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def check_ffmpeg() -> bool:
    """Verifies that ffmpeg and ffprobe are available in the system PATH, auto-discovering Windows WinGet paths if needed."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return True

    # Windows auto-discovery for WinGet / common install locations
    if os.name == "nt":
        candidates = []
        local_app_data = os.getenv("LOCALAPPDATA")
        if local_app_data:
            winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.exists():
                for pkg in winget_pkgs.glob("Gyan.FFmpeg*"):
                    candidates.extend(pkg.glob("**/bin/ffmpeg.exe"))
                    candidates.extend(pkg.glob("**/ffmpeg.exe"))
        
        common_paths = [
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(os.getenv("PROGRAMFILES", "C:\\Program Files")) / "ffmpeg" / "bin" / "ffmpeg.exe",
        ]
        candidates.extend([p for p in common_paths if p.is_file()])

        for cand in candidates:
            if cand.is_file():
                bin_dir = str(cand.parent)
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                try:
                    from pydub import AudioSegment
                    AudioSegment.converter = str(cand)
                    ffprobe_candidate = cand.parent / "ffprobe.exe"
                    if ffprobe_candidate.is_file():
                        AudioSegment.ffprobe = str(ffprobe_candidate)
                except Exception:
                    pass
                if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                    return True

    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def ensure_ffmpeg():
    """Raises a clear, actionable error if FFmpeg is not found."""
    if not check_ffmpeg():
        raise RuntimeError(
            "FFmpeg was not found in your system PATH!\n"
            "Pydub and yt-dlp require FFmpeg for audio processing.\n"
            "To install on Windows:\n"
            "  1. Run in PowerShell (Admin or normal): winget install Gyan.FFmpeg\n"
            "  2. Or download a build from https://www.gyan.dev/ffmpeg/builds/ and add the 'bin' directory to PATH.\n"
            "  3. Restart your terminal / VS Code window after installing."
        )


def format_timestamp(seconds: float, force_hours: bool = False) -> str:
    """
    Converts seconds into [HH:MM:SS] or [MM:SS] timestamp.
    If seconds >= 3600 or force_hours=True, formats as [HH:MM:SS].
    """
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0 or force_hours:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def split_audio_into_chunks(
    audio_path: Path,
    chunk_dir: Path,
    segment_time: int = 900,
) -> List[Path]:
    """
    Splits raw input audio into 15-minute (900-second) 16kHz mono .wav chunks using FFmpeg.
    This prevents massive NumPy spectrogram RAM allocations (~2.5 GiB MemoryError on long broadcasts).
    """
    ensure_ffmpeg()
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_pattern = chunk_dir / "chunk_%03d.wav"
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(audio_path),
        "-f", "segment",
        "-segment_time", str(segment_time),
        "-ar", "16000",
        "-ac", "1",
        str(chunk_pattern),
    ]
    logger.info(f"Splitting audio with FFmpeg into {segment_time}s 16kHz mono chunks: {audio_path}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        logger.error(f"FFmpeg chunking error: {res.stderr}")
        raise RuntimeError(f"FFmpeg failed to split audio into chunks: {res.stderr}")

    chunks = sorted(list(chunk_dir.glob("chunk_*.wav")))
    if not chunks:
        raise FileNotFoundError(f"No audio chunks generated from {audio_path}")
    logger.info(f"Generated {len(chunks)} audio chunk(s) in {chunk_dir}")
    return chunks


def download_youtube_audio(url: str, output_dir: Path) -> Path:
    """
    Downloads audio from a YouTube URL using yt-dlp.
    Extracts as high quality mp3.
    """
    import yt_dlp

    ensure_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(output_dir / "source_audio.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }

    logger.info(f"Downloading YouTube audio from: {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # Target mp3 file
        expected_path = output_dir / "source_audio.mp3"
        if expected_path.exists():
            return expected_path
        
        # Search for any audio file created
        candidates = list(output_dir.glob("source_audio.*"))
        if candidates:
            return candidates[0]
            
        raise FileNotFoundError("Failed to locate downloaded audio file from yt-dlp.")


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    segment_time: int = 900,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> str:
    """
    Transcribes audio using faster-whisper on CPU with int8 quantization.
    Splits audio into 15-minute (900s) 16kHz mono chunks on disk via FFmpeg
    to avoid massive RAM allocation crashes on multi-hour broadcasts.
    Transcribes each chunk sequentially with vad_filter=True, offsets timestamps
    by chunk_index * segment_time ([HH:MM:SS]), and deletes each chunk immediately.
    """
    # PyAV compatibility patch for av >= 15 metadata_errors change
    try:
        import av
        if not hasattr(av, "_metadata_errors_patched"):
            _orig_open = av.open
            def _patched_open(*args, **kwargs):
                kwargs.pop("metadata_errors", None)
                return _orig_open(*args, **kwargs)
            av.open = _patched_open
            av._metadata_errors_patched = True
    except Exception:
        pass

    ensure_ffmpeg()
    chunk_dir = audio_path.parent / f"whisper_chunks_{uuid.uuid4().hex[:8]}"
    chunks = split_audio_into_chunks(audio_path, chunk_dir, segment_time=segment_time)

    from faster_whisper import WhisperModel

    logger.info(f"Loading faster-whisper model '{model_size}' (CPU int8)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    total_chunks = len(chunks)
    logger.info(f"Beginning chunked transcription: {total_chunks} chunk(s) to process sequentially with vad_filter=True...")
    transcript_lines: List[str] = []

    for idx, chunk_file in enumerate(chunks):
        chunk_offset = idx * segment_time
        logger.info(f"Transcribing chunk {idx + 1}/{total_chunks}: {chunk_file.name} (offset: {chunk_offset}s)...")
        if progress_callback:
            try:
                progress_callback(idx + 1, total_chunks)
            except Exception:
                pass

        segments, info = model.transcribe(str(chunk_file), beam_size=5, vad_filter=True)
        for segment in segments:
            abs_start = chunk_offset + segment.start
            ts = format_timestamp(abs_start, force_hours=True)
            text = segment.text.strip()
            if text:
                transcript_lines.append(f"{ts} {text}")

        # Immediately delete chunk file after transcription to keep RAM and disk minimal
        try:
            chunk_file.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(f"Failed to delete chunk {chunk_file}: {e}")

    # Clean up chunk directory
    try:
        shutil.rmtree(chunk_dir, ignore_errors=True)
    except Exception:
        pass

    full_transcript = "\n".join(transcript_lines)
    logger.info(f"Transcription complete across {total_chunks} chunk(s). Total lines: {len(transcript_lines)}")
    return full_transcript


def estimate_transcript_duration_seconds(transcript: str) -> float:
    """Estimates the source audio duration in seconds from transcript timestamps."""
    matches = re.findall(r"\[(?:(\d+):)?(\d{2}):(\d{2})\]", transcript)
    max_sec = 0.0
    for h, m, s in matches:
        hours = int(h) if h else 0
        minutes = int(m)
        seconds = int(s)
        total = hours * 3600 + minutes * 60 + seconds
        if total > max_sec:
            max_sec = float(total)
    return max_sec


def count_script_words(script_turns: List[Dict[str, str]]) -> int:
    """Calculates total spoken words across all script dialogue turns."""
    return sum(len(turn.get("text", "").split()) for turn in script_turns)


def enforce_word_count_guardrail(
    script_turns: List[Dict[str, str]],
    max_words: int = 2600,
    closing_text: str = "What an unforgettable match. That puts a wrap on our breakdown—thanks for tuning in, and we'll catch you on the next edition!",
) -> List[Dict[str, str]]:
    """
    Hard Word-Count Guardrail:
    Caps the podcast at max_words (~2,600 words, roughly 17-18 minutes of TTS speech).
    If the dialogue exceeds max_words, safely truncates turns at the last complete exchange
    and appends a natural closing sign-off turn from the co-host.
    """
    total_words = count_script_words(script_turns)
    if total_words <= max_words:
        return script_turns

    logger.warning(
        f"Script exceeded word guardrail ({total_words} words > {max_words} words limit). "
        "Enforcing safety cap and truncating cleanly at natural host boundary..."
    )

    reserve_words = len(closing_text.split())
    budget = max(100, max_words - reserve_words)

    truncated: List[Dict[str, str]] = []
    accumulated_words = 0

    for turn in script_turns:
        turn_words = len(turn.get("text", "").split())
        if accumulated_words + turn_words > budget:
            break
        truncated.append(turn)
        accumulated_words += turn_words

    if truncated:
        last_speaker = truncated[-1].get("speaker", "Host1")
        next_speaker = "Host2" if last_speaker == "Host1" else "Host1"
        truncated.append({"speaker": next_speaker, "text": closing_text})
    else:
        truncated = script_turns[:2]

    final_word_count = count_script_words(truncated)
    logger.info(f"Guardrail enforced: script capped at {len(truncated)} turns ({final_word_count} words).")
    return truncated


def generate_podcast_script(
    transcript: str,
    api_key: Optional[str] = None,
    host1_name: str = "Coach Andrew",
    host2_name: str = "Emma Vance",
) -> List[Dict[str, str]]:
    """
    Uses Google Gemini 2.5 Flash via the official google-genai SDK to generate
    an energetic, two-host sports debate/recap podcast script from the commentary.
    Scales target length dynamically:
      - Short events (<30m): 2-4 minutes (~300-600 words).
      - Long matches (30m to 4+ hours): strictly 10-15 minutes (max 20 min / 2,400 words).
    Enforces strict JSON output and applies a 2,600 word post-generation safety guardrail.
    """
    from google import genai
    from google.genai import types

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key or key.strip() in ("", "your_gemini_api_key_here"):
        raise ValueError(
            "GEMINI_API_KEY is missing or invalid! Please set your Gemini API key in your .env file or UI."
        )

    client = genai.Client(api_key=key.strip(), http_options={"api_version": "v1beta"})

    duration_sec = estimate_transcript_duration_seconds(transcript)
    if duration_sec >= 1800:
        duration_guideline = f"""- Source Broadcast Duration: Long broadcast (~{int(duration_sec // 60)} minutes / {duration_sec / 3600:.1f} hours).
- Dynamic Target Length: Produce an in-depth 10 to 15 minute podcast script (approx 1,500 to 2,200 words total across dialogue turns). Strictly NEVER exceed 20 minutes max (hard upper ceiling: 2,400 words total).
- Editorial Filtering: Do NOT provide minute-by-minute routine play-by-play filler (skip routine midfield passes, throw-ins, and uneventful possessions). Curate and debate ONLY the 5 to 8 major turning points, crucial highlights, game-defining plays, tactical masterclasses or blunders, controversial referee decisions, and final match takeaways."""
    else:
        duration_guideline = f"""- Source Broadcast Duration: Short event / highlight (~{max(1, int(duration_sec // 60))} minutes).
- Dynamic Target Length: Produce a punchy 2 to 4 minute podcast script (approx 300 to 600 words total across ~16 to 24 dialogue turns).
- Editorial Filtering: Focus strictly on the primary highlights, electric turning points, and final verdicts without routine filler."""

    system_prompt = f"""You are an elite, Emmy-winning sports podcast executive producer and writer.
You turn live, raw, timestamped sports commentary transcripts into an electric, highly engaging two-host sports debate podcast.

Your two hosts are:
- Host 1 ({host1_name}): Former athlete and tactical color commentator. High-energy, loud reactions, breaks down big plays, clutch mentality, gut instinct, and athletic execution.
- Host 2 ({host2_name}): Sharp, analytical anchor and savvy debate partner. Fast-paced, challenges hot takes, highlights stats, crowd momentum, and turning points.

Duration & Editorial Scope:
{duration_guideline}

Requirements:
1. Editorial Filtering: Skip routine play-by-play filler. Focus strictly on major turning points, pivotal plays, momentum shifts, controversies, and final takeaways.
2. Structure the conversation naturally:
   - Cold Open / Hook: Jump straight into the drama and insanity of what just went down (no boring "Welcome to our podcast" cliches).
   - Breakdown of Key Moments: Walk through pivotal turning points in chronological or narrative order, debating strategy, referee calls, and athlete execution.
   - Closing Take: Quick concluding verdicts and hot takes.
3. Natural Banter: Use realistic interruptions, reactions ("Are you kidding me?!", "Come on, Andrew!", "Look at that replay!"), authentic banter, and punchy cadence. Keep each turn between 1 and 3 sentences.
4. Output format: You MUST return a STRICT JSON array of objects with keys "speaker" (strictly "Host1" or "Host2") and "text".
Example:
[
  {{"speaker": "Host1", "text": "Emma, did we just witness one of the most unbelievable comebacks in sports history, or am I losing my mind?!"}},
  {{"speaker": "Host2", "text": "Andrew, my heart is still pounding! When they were down by two scores with three minutes left, I thought it was completely over."}}
]
"""

    user_prompt = f"""Here is the timestamped commentary transcript from the event:

--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---

Generate the complete two-host podcast script now. Remember: Output ONLY the strict JSON array."""

    logger.info("Calling Gemini 2.5 Flash for sports podcast script generation...")
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.75,
        ),
    )

    raw_text = response.text.strip()
    # Strip markdown code blocks if present
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)

    try:
        script_turns = json.loads(raw_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON from Gemini response: {raw_text[:200]}")
        raise ValueError(f"Gemini did not return valid JSON: {e}")

    # Validate structure
    cleaned_turns = []
    for turn in script_turns:
        speaker = turn.get("speaker", "Host1")
        if speaker not in ("Host1", "Host2"):
            speaker = "Host1" if "1" in str(speaker) else "Host2"
        text = str(turn.get("text", "")).strip()
        if text:
            cleaned_turns.append({"speaker": speaker, "text": text})

    if not cleaned_turns:
        raise ValueError("Generated script contains no valid dialogue turns.")

    # Enforce hard word-count guardrail (max 2,600 words)
    final_turns = enforce_word_count_guardrail(cleaned_turns, max_words=2600)

    logger.info(f"Script generated successfully. Total dialogue turns: {len(final_turns)} ({count_script_words(final_turns)} words)")
    return final_turns


async def synthesize_dialogue_turns(
    script_turns: List[Dict[str, str]],
    output_dir: Path,
    host1_voice: str = "en-US-AndrewNeural",
    host2_voice: str = "en-US-EmmaNeural",
    progress_callback: Optional[Callable[[int, int], Coroutine[Any, Any, None]]] = None,
) -> List[Path]:
    """
    Synthesizes each dialogue line asynchronously using Microsoft Edge TTS.
    Saves individual temporary .mp3 clips.
    """
    import edge_tts

    output_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: List[Path] = []
    total = len(script_turns)

    logger.info(f"Synthesizing {total} audio clips using Edge TTS...")
    for idx, turn in enumerate(script_turns):
        speaker = turn["speaker"]
        text = turn["text"]
        voice = host1_voice if speaker == "Host1" else host2_voice
        clip_path = output_dir / f"turn_{idx:03d}_{speaker}.mp3"

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(clip_path))
        clip_paths.append(clip_path)

        if progress_callback:
            await progress_callback(idx + 1, total)

    return clip_paths


def stitch_podcast_audio(
    clip_paths: List[Path],
    final_output_path: Path,
    pause_ms: int = 250,
) -> Path:
    """
    Concatenates dialogue clips with natural 250ms pauses using pydub.
    Exports the final polished podcast MP3 and cleans up clip files.
    """
    from pydub import AudioSegment

    ensure_ffmpeg()
    final_output_path.parent.mkdir(parents=True, exist_ok=True)

    silence = AudioSegment.silent(duration=pause_ms)
    combined = AudioSegment.empty()

    logger.info(f"Stitching {len(clip_paths)} clips into final podcast...")
    for i, clip_file in enumerate(clip_paths):
        if not clip_file.exists():
            continue
        segment = AudioSegment.from_file(str(clip_file))
        if i > 0:
            combined += silence
        combined += segment

    # Export final audio file
    combined.export(str(final_output_path), format="mp3", bitrate="192k")
    logger.info(f"Final podcast exported to: {final_output_path}")

    # Clean up intermediate clips
    for clip_file in clip_paths:
        try:
            if clip_file.exists():
                clip_file.unlink()
        except Exception as e:
            logger.warning(f"Failed to remove clip {clip_file}: {e}")

    return final_output_path


async def execute_pipeline(
    input_source: str,
    is_url: bool,
    job_id: str,
    base_dir: Path,
    gemini_api_key: Optional[str] = None,
    whisper_model: str = "base",
    host1_voice: str = "en-US-AndrewNeural",
    host2_voice: str = "en-US-EmmaNeural",
    event_callback: Optional[Callable[[str, int, str, Optional[Dict[str, Any]]], Coroutine[Any, Any, None]]] = None,
) -> Dict[str, Any]:
    """
    End-to-End Orchestrator:
    1. Ingest (Download or local file copy)
    2. Transcribe (faster-whisper)
    3. Script Generation (Gemini 2.5 Flash)
    4. Voice Synthesis (edge-tts)
    5. Audio Stitching (pydub)
    6. Cleanup
    """
    ensure_ffmpeg()

    job_temp_dir = base_dir / "temp" / job_id
    output_dir = base_dir / "output"
    job_temp_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_mp3_path = output_dir / f"podcast_{job_id}.mp3"

    async def notify(step: str, percent: int, msg: str, data: Optional[Dict[str, Any]] = None):
        if event_callback:
            await event_callback(step, percent, msg, data)

    try:
        # Step 1: Ingest
        await notify("downloading", 10, "Fetching sports commentary audio...")
        if is_url:
            audio_source = await asyncio.to_thread(download_youtube_audio, input_source, job_temp_dir)
        else:
            # Local file path provided
            local_src = Path(input_source)
            if not local_src.exists():
                raise FileNotFoundError(f"Local file does not exist: {input_source}")
            audio_source = job_temp_dir / f"source_audio{local_src.suffix}"
            shutil.copy2(local_src, audio_source)

        await notify("downloading", 25, "Audio acquisition complete.")

        # Step 2: Transcribe (15-minute FFmpeg chunks to prevent RAM allocation crashes)
        await notify("transcribing", 30, f"Preparing 15-min audio chunks and transcribing with faster-whisper ({whisper_model})...")
        loop = asyncio.get_running_loop()

        def on_chunk_prog(current_chunk: int, total_chunks: int):
            pct = 30 + int((current_chunk / total_chunks) * 20)
            try:
                asyncio.run_coroutine_threadsafe(
                    notify("transcribing", pct, f"Transcribing chunk {current_chunk} of {total_chunks} with faster-whisper..."),
                    loop,
                )
            except Exception:
                pass

        transcript = await asyncio.to_thread(
            transcribe_audio,
            audio_source,
            whisper_model,
            900,
            on_chunk_prog,
        )
        if not transcript.strip():
            raise ValueError("Transcription produced an empty result. Ensure the audio contains clear speech.")

        await notify("transcribing", 50, "Timestamped transcription ready.", {"transcript": transcript})

        # Step 3: Script Generation
        await notify("scripting", 55, "Directing two-host sports debate script with Gemini 2.5 Flash...")
        h1_name = os.getenv("HOST1_NAME", "Coach Andrew")
        h2_name = os.getenv("HOST2_NAME", "Emma Vance")
        script_turns = await asyncio.to_thread(
            generate_podcast_script,
            transcript=transcript,
            api_key=gemini_api_key,
            host1_name=h1_name,
            host2_name=h2_name,
        )
        await notify("scripting", 70, "Podcast script finalized.", {"script": script_turns})

        # Step 4: Voice Synthesis
        await notify("voicing", 75, "Synthesizing dialogue lines with Edge TTS neural voices...")

        async def voice_prog(current: int, total: int):
            pct = 75 + int((current / total) * 15)
            await notify("voicing", pct, f"Voicing line {current} of {total}...")

        clip_paths = await synthesize_dialogue_turns(
            script_turns=script_turns,
            output_dir=job_temp_dir / "clips",
            host1_voice=host1_voice,
            host2_voice=host2_voice,
            progress_callback=voice_prog,
        )

        # Step 5: Audio Assembly & Mixing
        await notify("mixing", 92, "Mixing audio, inserting cadence pauses, and mastering MP3...")
        await asyncio.to_thread(stitch_podcast_audio, clip_paths, final_mp3_path, pause_ms=250)

        # Cleanup source audio in temp dir
        try:
            shutil.rmtree(job_temp_dir, ignore_errors=True)
        except Exception:
            pass

        result_data = {
            "job_id": job_id,
            "filename": final_mp3_path.name,
            "download_url": f"/api/download/{final_mp3_path.name}",
            "audio_url": f"/output/{final_mp3_path.name}",
            "transcript": transcript,
            "script": script_turns,
        }

        await notify("completed", 100, "Sports podcast generated successfully!", result_data)
        return result_data

    except Exception as e:
        logger.exception(f"Pipeline failed for job {job_id}: {e}")
        await notify("error", 0, str(e), {"error": str(e)})
        # Attempt cleanup
        try:
            shutil.rmtree(job_temp_dir, ignore_errors=True)
        except Exception:
            pass
        raise
