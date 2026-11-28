"""
CommentaryToPodcast — Pre-flight Environment & Dependency Health Check
Run with: python test_setup.py
Checks all packages, ffmpeg, and .env configuration before running the main app.
"""

import importlib
import os
import shutil
import sys
from pathlib import Path

# ─────────────────────────────────────────
# Terminal colour helpers (Windows-safe)
# ─────────────────────────────────────────
def _colour(code: int, text: str) -> str:
    return f"\033[{code}m{text}\033[0m"

GREEN  = lambda t: _colour(92, t)
RED    = lambda t: _colour(91, t)
YELLOW = lambda t: _colour(93, t)
BOLD   = lambda t: _colour(1, t)
DIM    = lambda t: _colour(2, t)

PASS   = GREEN("  ✔  PASS")
FAIL   = RED("  ✘  FAIL")
WARN   = YELLOW("  ⚠  WARN")

# Enable ANSI on older Windows terminals
if sys.platform == "win32":
    os.system("")

failures: list[str] = []
warnings: list[str] = []


def _check(label: str, ok: bool, detail: str = "", warn: bool = False):
    if ok:
        status = PASS
    elif warn:
        status = WARN
        warnings.append(label)
    else:
        status = FAIL
        failures.append(label)
    suffix = DIM(f"  — {detail}") if detail else ""
    print(f"{status}  {label}{suffix}")


# ─────────────────────────────────────────
# Section 1 — Python version
# ─────────────────────────────────────────
print()
print(BOLD("━━━  1. Python Version  ━━━"))
major, minor = sys.version_info.major, sys.version_info.minor
py_ok = (major == 3 and 10 <= minor <= 13)
_check(f"Python {sys.version}", py_ok, "need 3.10–3.13", warn=not py_ok)


# ─────────────────────────────────────────
# Section 2 — Required Python packages
# ─────────────────────────────────────────
print()
print(BOLD("━━━  2. Required Python Packages  ━━━"))

PACKAGES = [
    ("yt_dlp",         "yt-dlp",         "YouTube audio downloader"),
    ("faster_whisper", "faster-whisper", "CPU speech-to-text engine"),
    ("google.genai",   "google-genai",   "Gemini 2.5 Flash SDK"),
    ("edge_tts",       "edge-tts",       "Microsoft neural TTS"),
    ("pydub",          "pydub",          "Audio stitching"),
    ("fastapi",        "fastapi",        "Web framework"),
    ("uvicorn",        "uvicorn",        "ASGI server"),
    ("dotenv",         "python-dotenv",  "Env file loader"),
    ("aiofiles",       "aiofiles",       "Async file I/O"),
    ("jinja2",         "Jinja2",         "HTML templating"),
]

for import_name, pkg_name, desc in PACKAGES:
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", "?")
        _check(f"{pkg_name}  ({desc})", True, f"v{ver}")
    except ImportError as exc:
        _check(f"{pkg_name}  ({desc})", False, str(exc))


# ─────────────────────────────────────────
# Section 3 — FFmpeg in PATH
# ─────────────────────────────────────────
print()
print(BOLD("━━━  3. FFmpeg  ━━━"))

# Try pipeline's auto-discovery if not immediately in PATH
try:
    import pipeline as _p
    _p.check_ffmpeg()
except Exception:
    pass

ffmpeg_path  = shutil.which("ffmpeg")
ffprobe_path = shutil.which("ffprobe")

_check("ffmpeg binary",  bool(ffmpeg_path),  ffmpeg_path  or "not found — run: winget install Gyan.FFmpeg")
_check("ffprobe binary", bool(ffprobe_path), ffprobe_path or "not found — usually bundled with ffmpeg")

if ffmpeg_path and ffprobe_path:
    import subprocess
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, timeout=5
        )
        first_line = result.stdout.splitlines()[0] if result.stdout else "?"
        _check("ffmpeg executes cleanly", True, first_line)
    except Exception as exc:
        _check("ffmpeg executes cleanly", False, str(exc))


# ─────────────────────────────────────────
# Section 4 — .env file & GEMINI_API_KEY
# ─────────────────────────────────────────
print()
print(BOLD("━━━  4. .env Configuration  ━━━"))

project_root = Path(__file__).resolve().parent
env_path = project_root / ".env"
env_example = project_root / ".env.example"

_check(".env file exists", env_path.exists(),
       str(env_path) if env_path.exists() else "not found — copy .env.example to .env")

if env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(env_path)

    api_key = os.getenv("GEMINI_API_KEY", "")
    key_set  = bool(api_key) and api_key not in ("", "your_gemini_api_key_here")
    masked   = f"{api_key[:8]}…{api_key[-4:]}" if len(api_key) > 12 else "** too short **"
    _check("GEMINI_API_KEY is set",   key_set, masked if key_set else "placeholder value detected — please set a real key")
    _check("Key length looks valid", key_set and len(api_key) > 20, f"{len(api_key)} chars")

    whisper_model = os.getenv("WHISPER_MODEL", "")
    _check("WHISPER_MODEL configured", whisper_model in ("tiny", "base", "small", "medium", "large"), whisper_model or "(not set, defaults to base)")

    host1_voice = os.getenv("HOST1_VOICE", "")
    host2_voice = os.getenv("HOST2_VOICE", "")
    _check("HOST1_VOICE configured", bool(host1_voice), host1_voice or "not set")
    _check("HOST2_VOICE configured", bool(host2_voice), host2_voice or "not set")

_check(".env.example exists (for reference)", env_example.exists(), str(env_example))


# ─────────────────────────────────────────
# Section 5 — Project file structure
# ─────────────────────────────────────────
print()
print(BOLD("━━━  5. Project File Structure  ━━━"))

EXPECTED_FILES = [
    "main.py",
    "pipeline.py",
    "requirements.txt",
    ".env.example",
    "templates/index.html",
]

for rel in EXPECTED_FILES:
    path = project_root / rel
    _check(rel, path.exists(), str(path.stat().st_size) + " bytes" if path.exists() else "MISSING")

for dir_name in ("temp", "output"):
    d = project_root / dir_name
    exists = d.exists() and d.is_dir()
    _check(f"{dir_name}/ directory", exists, str(d) if exists else "will be created on first run")


# ─────────────────────────────────────────
# Section 6 — Pipeline module imports
# ─────────────────────────────────────────
print()
print(BOLD("━━━  6. Pipeline Module Import Check  ━━━"))

try:
    import sys as _sys
    _sys.path.insert(0, str(project_root))
    import pipeline as _pipe
    _check("pipeline.py imports cleanly", True)

    funcs = ["check_ffmpeg", "ensure_ffmpeg", "format_timestamp",
             "split_audio_into_chunks", "transcribe_audio",
             "generate_podcast_script", "enforce_word_count_guardrail",
             "synthesize_dialogue_turns", "stitch_podcast_audio", "execute_pipeline"]
    for fn in funcs:
        _check(f"  pipeline.{fn}", hasattr(_pipe, fn))
except Exception as exc:
    _check("pipeline.py imports cleanly", False, str(exc))

try:
    import main as _main
    _check("main.py imports cleanly", True)
    _check("  FastAPI app object present", hasattr(_main, "app"))
except Exception as exc:
    _check("main.py imports cleanly", False, str(exc))


# ─────────────────────────────────────────
# Summary
# ─────────────────────────────────────────
print()
print(BOLD("━━━  Summary  ━━━"))
total = len(failures) + len(warnings)

if not failures and not warnings:
    print(GREEN("🏆  All checks passed! You're good to run:  python main.py"))
elif not failures:
    print(YELLOW(f"⚠   {len(warnings)} warning(s) — app should still work but review the items above."))
    for w in warnings:
        print(YELLOW(f"    • {w}"))
else:
    print(RED(f"✘   {len(failures)} failure(s) must be resolved before running the app:"))
    for f in failures:
        print(RED(f"    • {f}"))
    if warnings:
        print(YELLOW(f"\n    Plus {len(warnings)} warning(s):"))
        for w in warnings:
            print(YELLOW(f"    • {w}"))
    sys.exit(1)
