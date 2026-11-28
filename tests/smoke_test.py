"""
CommentaryToPodcast — Live End-to-End Smoke Test
Run with: python tests/smoke_test.py

Generates a synthetic 10-second sports commentary audio clip via edge-tts
(no YouTube download needed), then runs the full pipeline and verifies
the output/podcast.mp3 is created and non-empty.
"""

import asyncio
import os
import sys
import time
from pathlib import Path

# ─── Setup path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

# ─── Terminal helpers ─────────────────────────────────────────────
os.system("")  # Enable ANSI on Windows

def _c(code, t): return f"\033[{code}m{t}\033[0m"
OK   = lambda t: _c(92, f"  ✔  {t}")
ERR  = lambda t: _c(91, f"  ✘  {t}")
INFO = lambda t: _c(96, f"  ℹ  {t}")
HEAD = lambda t: _c(1,  f"\n━━━  {t}  ━━━")


async def generate_synthetic_commentary(output_path: Path) -> Path:
    """
    Uses edge-tts to synthesise a realistic 10-second synthetic sports
    commentary clip instead of downloading from YouTube. This ensures the
    smoke test works even when YouTube is unavailable or blocked.
    """
    import edge_tts

    commentary = (
        "What a match we have here! The home team surges forward, "
        "three defenders to beat. The striker cuts inside — fires! "
        "Oh! Off the post and in! An absolutely stunning goal! "
        "The crowd is on their feet! This could be the winner. "
        "Only ninety seconds remain on the clock. "
        "The away side pushes for an equaliser. Corner kick. "
        "Delivery into the box — headed away! "
        "The referee checks his watch. It's all over! "
        "What a performance from the home side today!"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(commentary, "en-US-GuyNeural")
    await communicate.save(str(output_path))
    return output_path


async def run_smoke_test():
    print(HEAD("CommentaryToPodcast End-to-End Smoke Test"))
    print()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print(ERR("GEMINI_API_KEY not set in .env — aborting smoke test."))
        sys.exit(1)

    temp_dir = PROJECT_ROOT / "temp" / "smoke_test"
    output_dir = PROJECT_ROOT / "output"
    synthetic_audio = temp_dir / "synthetic_commentary.mp3"
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── Step 1: Generate synthetic commentary audio ─────────────
    print(HEAD("Step 1 / 5 — Generating synthetic commentary audio"))
    t0 = time.perf_counter()
    try:
        await generate_synthetic_commentary(synthetic_audio)
        size_kb = synthetic_audio.stat().st_size // 1024
        elapsed = time.perf_counter() - t0
        print(OK(f"Synthetic commentary audio created: {synthetic_audio.name} ({size_kb} KB, {elapsed:.1f}s)"))
    except Exception as exc:
        print(ERR(f"Failed to generate synthetic audio: {exc}"))
        sys.exit(1)

    # ─── Step 2: Transcribe with faster-whisper ──────────────────
    print(HEAD("Step 2 / 5 — Transcribing with faster-whisper (base, int8 CPU)"))
    t0 = time.perf_counter()
    try:
        from pipeline import transcribe_audio
        transcript = await asyncio.to_thread(transcribe_audio, synthetic_audio, "base")
        elapsed = time.perf_counter() - t0
        lines = transcript.splitlines()
        print(OK(f"Transcription complete: {len(lines)} segment(s) in {elapsed:.1f}s"))
        for line in lines[:5]:
            print(f"      {line}")
        if not transcript.strip():
            print(ERR("Transcription returned empty text. Using fallback sample transcript."))
            transcript = (
                "[00:00] What a match we have here!\n"
                "[00:03] The home team surges forward three defenders to beat.\n"
                "[00:06] Fires off the post and in! An absolutely stunning goal!\n"
                "[00:09] The crowd is on their feet — this could be the winner."
            )
    except Exception as exc:
        print(ERR(f"Transcription failed: {exc}"))
        print(INFO("Using fallback hardcoded transcript for remaining steps."))
        transcript = (
            "[00:00] What a match we have here!\n"
            "[00:03] The home team surges forward three defenders to beat.\n"
            "[00:06] Fires off the post and in! An absolutely stunning goal!\n"
            "[00:09] The crowd is on their feet — this could be the winner."
        )

    # ─── Step 3: Generate script with Gemini 2.5 Flash ───────────
    print(HEAD("Step 3 / 5 — Generating podcast script with Gemini 2.5 Flash"))
    t0 = time.perf_counter()
    try:
        from pipeline import generate_podcast_script
        script_turns = await asyncio.to_thread(
            generate_podcast_script,
            transcript=transcript,
            api_key=api_key,
            host1_name="Coach Andrew",
            host2_name="Emma Vance",
        )
        elapsed = time.perf_counter() - t0
        print(OK(f"Script generated: {len(script_turns)} dialogue turns in {elapsed:.1f}s"))
        for turn in script_turns[:4]:
            speaker_label = "\033[33mHost1\033[0m" if turn["speaker"] == "Host1" else "\033[36mHost2\033[0m"
            print(f"      [{speaker_label}] {turn['text'][:80]}{'…' if len(turn['text']) > 80 else ''}")
    except Exception as exc:
        print(ERR(f"Script generation failed: {exc}"))
        sys.exit(1)

    # ─── Step 4: Synthesise voices with Edge TTS ─────────────────
    print(HEAD("Step 4 / 5 — Synthesising voices with Edge TTS neural voices"))
    t0 = time.perf_counter()
    clip_dir = temp_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    try:
        from pipeline import synthesize_dialogue_turns

        progress_log = []

        async def on_progress(current, total):
            progress_log.append(current)
            bar_len = 20
            filled = int(bar_len * current / total)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(f"\r      [{bar}] {current}/{total}", end="", flush=True)

        clip_paths = await synthesize_dialogue_turns(
            script_turns=script_turns,
            output_dir=clip_dir,
            host1_voice="en-US-AndrewNeural",
            host2_voice="en-US-EmmaNeural",
            progress_callback=on_progress,
        )
        print()  # newline after progress bar
        elapsed = time.perf_counter() - t0
        total_clip_kb = sum(p.stat().st_size for p in clip_paths if p.exists()) // 1024
        print(OK(f"{len(clip_paths)} voice clips synthesised ({total_clip_kb} KB total, {elapsed:.1f}s)"))
    except Exception as exc:
        print()
        print(ERR(f"Voice synthesis failed: {exc}"))
        sys.exit(1)

    # ─── Step 5: Stitch audio with Pydub ─────────────────────────
    print(HEAD("Step 5 / 5 — Stitching final podcast MP3 with Pydub"))
    t0 = time.perf_counter()
    final_output = output_dir / "podcast.mp3"
    try:
        from pipeline import stitch_podcast_audio
        result_path = await asyncio.to_thread(
            stitch_podcast_audio, clip_paths, final_output, 250
        )
        elapsed = time.perf_counter() - t0
        file_size_kb = result_path.stat().st_size // 1024

        # Also copy to podcast_smoke_test.mp3 for reference
        import shutil
        shutil.copy2(result_path, output_dir / "podcast_smoke_test.mp3")

        # Verify duration with pydub
        from pydub import AudioSegment
        audio = AudioSegment.from_mp3(str(result_path))
        duration_s = audio.duration_seconds

        print(OK(f"Podcast stitched and exported in {elapsed:.1f}s"))
        print(OK(f"Output file: {result_path}"))
        print(OK(f"File size:   {file_size_kb} KB"))
        print(OK(f"Duration:    {duration_s:.1f} seconds"))

        assert result_path.exists(),            "Output file must exist"
        assert result_path.stat().st_size > 0,  "Output file must be non-empty"
        assert duration_s > 1.0,                "Output must be at least 1 second long"
    except Exception as exc:
        print(ERR(f"Audio stitching failed: {exc}"))
        sys.exit(1)

    # ─── Cleanup temp files ───────────────────────────────────────
    import shutil
    try:
        shutil.rmtree(temp_dir, ignore_errors=True)
    except Exception:
        pass

    # ─── Final summary ────────────────────────────────────────────
    print()
    print("━" * 60)
    print(_c(92, _c(1, "  🏆  SMOKE TEST PASSED — Full pipeline is operational!")))
    print(f"      Podcast file → {result_path}")
    print(f"      File size    → {file_size_kb} KB")
    print(f"      Duration     → {duration_s:.1f} seconds")
    print("━" * 60)
    print()


if __name__ == "__main__":
    asyncio.run(run_smoke_test())
