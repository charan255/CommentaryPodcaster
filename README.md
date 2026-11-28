# 🎙️ CommentaryToPodcast AI Studio

An end-to-end Python application that transforms live sports commentary (from a **YouTube URL** or **local audio file**) into an energetic, two-host AI sports podcast MP3 using **100% free/open-source tools** and **Google Gemini 2.5 Flash**.

---

## ⚡ Architecture & Pipeline

```mermaid
flowchart LR
    A["YouTube / Local Audio"] --> B["Ingest (yt-dlp)"]
    B --> C["faster-whisper (CPU int8)"]
    C --> D["Timestamped Transcript [MM:SS]"]
    D --> E["Gemini 2.5 Flash (google-genai)"]
    E --> F["Strict JSON Dialogue Turns"]
    F --> G["Edge TTS Neural Audio"]
    G --> H["Pydub Stitcher (250ms cadence)"]
    H --> I["podcast.mp3 & Web Studio"]
```

1. **Ingest (`yt-dlp`):** Extracts raw audio from any YouTube sports video into `temp/` as `.mp3`. Supports local audio file upload (`.mp3`, `.wav`, `.m4a`).
2. **Speech-to-Text (`faster-whisper`):** Runs the `base` or `small` model with `compute_type="int8"` on CPU (zero CUDA or GPU errors). Produces clean, chronological `[MM:SS]` timestamped commentary.
3. **Producer Scripting (`google-genai` + `gemini-2.5-flash`):** Prompts Gemini to analyze commentary highlights, controversial calls, and momentum shifts. Returns a strict JSON list of snappy dialogue turns (`[{"speaker": "Host1", "text": "..."}, {"speaker": "Host2", "text": "..."}]`) featuring:
   - **Host 1 (Coach Andrew):** High-energy, tactical former player and color analyst.
   - **Host 2 (Emma Vance):** Sharp, witty, fast-paced play-by-play anchor and debate challenger.
4. **Voice Synthesis (`edge-tts`):** Asynchronously synthesizes dialogue lines using natural Microsoft neural voices (`en-US-AndrewNeural` and `en-US-EmmaNeural`).
5. **Cadence & Stitching (`pydub`):** Automatically stitches individual speaker clips with natural `250ms` cadence gaps and exports to `output/podcast_<id>.mp3`. Cleans up temporary clips.
6. **Web Studio (`FastAPI`):** Single-page application with a sleek dark-mode (`#0B0B0B`) and metallic gold (`#D4AF37`) visual aesthetic, real-time Server-Sent Events (SSE) progress bar, script reader, and in-browser audio player.

---

## 🛠️ Prerequisites

1. **Python 3.10 to 3.13** installed.
2. **FFmpeg in PATH**: Required by `pydub` and `yt-dlp`.
   - On Windows PowerShell, install with one command:
     ```powershell
     winget install Gyan.FFmpeg
     ```
   - *Note:* Close and reopen PowerShell after installing so that `ffmpeg` is loaded into your `PATH`.
3. **Google Gemini API Key**: Free tier API key from [Google AI Studio](https://aistudio.google.com/).

---

## 🚀 Quickstart (Windows PowerShell)

Open PowerShell in the project directory:

```powershell
# 1. Navigate to the project root
cd d:\Workspace\Projects\CommentaryToPodcast

# 2. Create a virtual environment
python -m venv venv

# 3. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# (If PowerShell displays an ExecutionPolicy error, run:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
# then rerun .\venv\Scripts\Activate.ps1)

# 4. Install dependencies
pip install -r requirements.txt

# 5. Create your .env file from the template
Copy-Item .env.example .env

# 6. Open .env and add your Gemini API Key:
# GEMINI_API_KEY=your_gemini_api_key_here
notepad .env

# 7. Start the FastAPI Studio server
python main.py
```

Now open your browser and navigate to:
👉 **`http://127.0.0.1:8000`**

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(Required)* | Google Gemini API Key from Google AI Studio |
| `WHISPER_MODEL` | `base` | `base` (fast, low RAM) or `small` (higher accuracy) |
| `HOST1_VOICE` | `en-US-AndrewNeural` | Edge TTS voice for Host 1 |
| `HOST2_VOICE` | `en-US-EmmaNeural` | Edge TTS voice for Host 2 |
| `HOST1_NAME` | `Coach Andrew` | Name/Persona for Host 1 |
| `HOST2_NAME` | `Emma Vance` | Name/Persona for Host 2 |

---

## 📁 Project Structure

```text
CommentaryToPodcast/
├── .env.example            # Environment variables template
├── requirements.txt        # Python package dependencies
├── main.py                 # FastAPI application, SSE stream & REST endpoints
├── pipeline.py             # Audio ingestion, Whisper, Gemini, Edge-TTS, and Pydub engine
├── templates/
│   └── index.html          # Dark-mode (#0B0B0B) gold (#D4AF37) single-page studio
├── temp/                   # Temporary audio clips and scratch space (auto-cleaned)
└── output/                 # Generated podcast MP3 files
```

---

## 🔍 REST & SSE API Reference

- **`GET /`**: Main interactive podcast studio web page.
- **`GET /api/health`**: Diagnostic check for FFmpeg and Gemini API key status.
- **`POST /api/process`**: Starts a podcast generation job (`youtube_url` or uploaded `audio_file`). Returns `{"job_id": "..."}`.
- **`GET /api/stream/{job_id}`**: Server-Sent Events (SSE) live updates of steps (`downloading` → `transcribing` → `scripting` → `voicing` → `mixing` → `completed`).
- **`GET /api/download/{filename}`**: Downloads the mastered `.mp3` file.
- **`GET /output/{filename}`**: Direct streamable URL for HTML5 `<audio>` playback.
