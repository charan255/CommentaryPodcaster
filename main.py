"""
CommentaryToPodcast FastAPI Server
Provides web interface, REST endpoints, and Server-Sent Events (SSE) for live pipeline progress.
"""

import asyncio
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pipeline import check_ffmpeg, execute_pipeline

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
OUTPUT_DIR = BASE_DIR / "output"
TEMPLATES_DIR = BASE_DIR / "templates"

TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Commentary to Sports Podcast AI",
    description="Transform live sports commentary into an energetic two-host AI sports podcast MP3.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount output folder for audio streaming
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory job state and event queues for SSE
jobs: Dict[str, Dict[str, Any]] = {}
job_event_queues: Dict[str, asyncio.Queue] = {}

logger = logging.getLogger("commentary_api")
logging.basicConfig(level=logging.INFO)


@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Renders the single-page application."""
    ffmpeg_ready = check_ffmpeg()
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip() and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here")
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "ffmpeg_ready": ffmpeg_ready,
            "has_gemini_key": has_gemini_key,
            "default_h1_voice": os.getenv("HOST1_VOICE", "en-US-AndrewNeural"),
            "default_h2_voice": os.getenv("HOST2_VOICE", "en-US-EmmaNeural"),
            "default_whisper_model": os.getenv("WHISPER_MODEL", "base"),
        },
    )


@app.get("/api/health")
async def health_check():
    """Health status including FFmpeg and Gemini API key availability."""
    ffmpeg_ok = check_ffmpeg()
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip() and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here")
    return {
        "status": "ok",
        "ffmpeg_available": ffmpeg_ok,
        "gemini_key_configured": has_gemini_key,
        "default_whisper_model": os.getenv("WHISPER_MODEL", "base"),
    }


@app.post("/api/process")
async def start_processing(
    youtube_url: Optional[str] = Form(None),
    audio_file: Optional[UploadFile] = File(None),
    gemini_api_key: Optional[str] = Form(None),
    whisper_model: Optional[str] = Form("base"),
    host1_voice: Optional[str] = Form("en-US-AndrewNeural"),
    host2_voice: Optional[str] = Form("en-US-EmmaNeural"),
):
    """
    Initiates the processing pipeline for a YouTube URL or uploaded audio file.
    Returns job_id for SSE streaming.
    """
    if not check_ffmpeg():
        raise HTTPException(
            status_code=400,
            detail="FFmpeg is not installed on this system. Please run 'winget install Gyan.FFmpeg' in PowerShell and restart the server.",
        )

    resolved_api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_api_key or resolved_api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=400,
            detail="Gemini API Key is required. Please set GEMINI_API_KEY in .env or provide it in the UI.",
        )

    if not youtube_url and not audio_file:
        raise HTTPException(
            status_code=400,
            detail="Please provide either a valid YouTube URL or upload a local commentary audio file.",
        )

    job_id = str(uuid.uuid4())[:8]
    queue: asyncio.Queue = asyncio.Queue()
    job_event_queues[job_id] = queue

    jobs[job_id] = {
        "job_id": job_id,
        "step": "queued",
        "percent": 0,
        "message": "Job queued for processing...",
        "data": None,
        "error": None,
        "completed": False,
    }

    is_url = bool(youtube_url and youtube_url.strip())
    input_source = ""

    if is_url:
        input_source = youtube_url.strip()
    elif audio_file:
        # Save uploaded audio file locally
        job_temp_dir = TEMP_DIR / job_id
        job_temp_dir.mkdir(parents=True, exist_ok=True)
        file_ext = Path(audio_file.filename or "audio.mp3").suffix or ".mp3"
        dest_path = job_temp_dir / f"upload{file_ext}"
        with open(dest_path, "wb") as f:
            shutil.copyfileobj(audio_file.file, f)
        input_source = str(dest_path)

    # Event emitter callback
    async def pipeline_callback(step: str, percent: int, msg: str, data: Optional[Dict[str, Any]] = None):
        jobs[job_id]["step"] = step
        jobs[job_id]["percent"] = percent
        jobs[job_id]["message"] = msg
        if data:
            jobs[job_id]["data"] = data
        if step == "completed":
            jobs[job_id]["completed"] = True
        elif step == "error":
            jobs[job_id]["error"] = msg

        event_payload = {
            "step": step,
            "percent": percent,
            "message": msg,
            "data": data,
        }
        await queue.put(event_payload)

    # Run in background task
    async def run_worker():
        try:
            await execute_pipeline(
                input_source=input_source,
                is_url=is_url,
                job_id=job_id,
                base_dir=BASE_DIR,
                gemini_api_key=resolved_api_key,
                whisper_model=whisper_model or "base",
                host1_voice=host1_voice or "en-US-AndrewNeural",
                host2_voice=host2_voice or "en-US-EmmaNeural",
                event_callback=pipeline_callback,
            )
        except Exception as e:
            logger.error(f"Worker exception for job {job_id}: {e}")
            await pipeline_callback("error", 0, str(e), {"error": str(e)})

    asyncio.create_task(run_worker())

    return {"job_id": job_id, "status": "started"}


@app.get("/api/stream/{job_id}")
async def stream_job_events(job_id: str):
    """
    Server-Sent Events endpoint streaming real-time status and logs.
    """
    if job_id not in job_event_queues:
        raise HTTPException(status_code=404, detail="Job not found")

    queue = job_event_queues[job_id]

    async def event_generator():
        # Emit initial state if already progressed
        if job_id in jobs:
            current = jobs[job_id]
            yield f"data: {json.dumps({'step': current['step'], 'percent': current['percent'], 'message': current['message'], 'data': current['data']})}\n\n"

        while True:
            try:
                # 30 second timeout for keepalive
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                yield f"data: {json.dumps(event)}\n\n"

                if event["step"] in ("completed", "error"):
                    # Grace delay then break
                    await asyncio.sleep(0.5)
                    break
            except asyncio.TimeoutError:
                # Keepalive ping
                yield ": ping\n\n"
            except asyncio.CancelledError:
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    """Polling fallback for job progress."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/api/download/{filename}")
async def download_audio(filename: str):
    """Direct file download endpoint for the generated podcast MP3."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested podcast audio file not found.")

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="audio/mpeg",
    )


if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("  CommentaryToPodcast AI Studio starting on http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
