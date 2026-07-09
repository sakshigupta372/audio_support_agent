"""
FastAPI Server for Audio Customer Support Agent

Provides REST API endpoints that exercise the STT → LLM → TTS pipeline.

Start:
    python -m src.api.server
    # or
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload

Swagger UI available at: http://localhost:8000/docs
"""

import base64
import time
import logging
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

# Load .env at import time so the same code path works whether the server is
# started via `python -m src.api.server` OR `uvicorn src.api.server:app`.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.pipeline import (
    AudioSupportPipeline,
    PipelineConfig,
    PipelineStageError,
    create_pipeline,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Audio Customer Support Agent API",
    description="REST API for the STT → LLM → TTS pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline: Optional[AudioSupportPipeline] = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _default_whisper_model() -> str:
    """
    Pick a safe Whisper default for the current runtime.

    - Render free tier has a 512 MB memory limit and typically OOMs on
      Whisper `base`, so default to `tiny` there.
    - Everywhere else (local dev, HF Spaces, larger hosts), keep `base`.
    """
    if os.getenv("RENDER", "").lower() == "true":
        return "tiny"
    return "base"


def _default_stt_lazy_load() -> bool:
    """
    Enable STT lazy-load on Render by default to avoid startup OOM on free tier.
    """
    if os.getenv("RENDER", "").lower() == "true":
        return True
    return False


def _default_kb_lazy_load() -> bool:
    """
    Enable KB lazy-load on Render by default to avoid startup OOM from
    sentence-transformer model initialization in Chroma.
    """
    if os.getenv("RENDER", "").lower() == "true":
        return True
    return False


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TextRequest(BaseModel):
    text: str
    parameters: Optional[Dict[str, Any]] = {}


class HealthResponse(BaseModel):
    status: str
    components: Dict[str, bool]
    message: str


class TextResponse(BaseModel):
    """Response schema for ``POST /chat/text`` (unchanged shape)."""

    response_text: str
    audio_available: bool
    processing_time_ms: int


class TranscriptData(BaseModel):
    """User input + agent response captured during an audio interaction."""

    user_input: str
    agent_response: str


class ProcessingMetadata(BaseModel):
    """Per-stage latency breakdown – exposed for debugging."""

    stt_ms: Optional[int] = None
    llm_ms: Optional[int] = None
    tts_ms: Optional[int] = None


class EnhancedAudioResponse(BaseModel):
    """
    Successful JSON response for ``POST /chat/audio`` (mid-session spec).

    The audio is base64-encoded so it can sit alongside the transcript in
    a single JSON payload.
    """

    success: bool = True
    audio_response: str = Field(..., description="Base64-encoded MP3 of the agent's reply.")
    transcript: TranscriptData
    processing_time_ms: int
    processing_metadata: Optional[ProcessingMetadata] = None


class ErrorTranscript(BaseModel):
    """Null-valued transcript shape used in error responses."""

    user_input: Optional[str] = None
    agent_response: Optional[str] = None


class ErrorAudioResponse(BaseModel):
    """
    Structured error payload for ``POST /chat/audio`` matching the shape
    defined in ``mid_session_requirements/example_responses.json``.
    """

    success: bool = False
    error: str
    transcript: ErrorTranscript = Field(default_factory=ErrorTranscript)
    processing_time_ms: int = 0


# ---------------------------------------------------------------------------
# Lifecycle events
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """
    Initialize the pipeline on server start.

    Service selection:
      - STT : OpenAI Whisper  (local, no API key)
      - LLM : OpenAI GPT      (requires OPENAI_API_KEY in .env)
      - TTS : Edge TTS        (free Microsoft voices, no API key)
    """
    global pipeline

    try:
        logger.info("Starting Audio Support Agent API server …")

        stt_config = {
            # Whisper model size: tiny | base | small | medium | large
            # Render free tier memory is tight, so default there is `tiny`.
            # Set WHISPER_MODEL explicitly to override this behavior.
            "model": os.getenv("WHISPER_MODEL", _default_whisper_model()),
            # Render free tier can still OOM while loading tiny at startup.
            # Lazy-load defers Whisper allocation until the first audio request.
            "lazy_load": os.getenv(
                "STT_LAZY_LOAD",
                str(_default_stt_lazy_load()).lower(),
            ).lower() == "true",
        }

        llm_config = {
            # OPENAI_API_KEY must be set in .env (or as an env var)
            "api_key": os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
            "model": os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
            "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
            # On Render free tier, defer KB/embedding model load until first query.
            "lazy_kb_load": os.getenv(
                "KB_LAZY_LOAD",
                str(_default_kb_lazy_load()).lower(),
            ).lower() == "true",
        }

        tts_config = {
            # Any Edge TTS voice – run `edge-tts --list-voices` for options
            "voice": os.getenv("EDGE_TTS_VOICE", "en-US-AriaNeural"),
        }

        pipeline = await create_pipeline(stt_config, llm_config, tts_config)
        logger.info("Pipeline initialized and ready.")

    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        logger.warning(
            "Server will start without a pipeline. "
            "Most endpoints will return 503 until the pipeline is healthy."
        )


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup pipeline resources on server shutdown."""
    global pipeline
    if pipeline:
        logger.info("Shutting down pipeline …")
        await pipeline.cleanup()
        pipeline = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API metadata."""
    return {
        "message": "Audio Customer Support Agent API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Return the health status of every pipeline component."""
    global pipeline

    if not pipeline:
        return HealthResponse(
            status="unhealthy",
            components={
                "pipeline_initialized": False,
                "stt_ready": False,
                "llm_ready": False,
                "tts_ready": False,
            },
            message="Pipeline not initialized",
        )

    try:
        components = await pipeline.health_check()
        all_healthy = all(components.values())
        return HealthResponse(
            status="healthy" if all_healthy else "degraded",
            components=components,
            message="All components ready" if all_healthy else "One or more components not ready",
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="error",
            components={},
            message=f"Health check error: {e}",
        )


@app.post("/chat/text", response_model=TextResponse)
async def chat_text(request: TextRequest):
    """
    Process a text query through the LLM agent (+ TTS).

    Useful for testing the LLM/RAG component without uploading audio.
    """
    global pipeline

    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="text field must not be empty")

    try:
        start = time.time()
        response_text, response_audio = await pipeline.process_text(
            request.text, **request.parameters
        )
        elapsed_ms = int((time.time() - start) * 1000)

        return TextResponse(
            response_text=response_text,
            audio_available=bool(response_audio),
            processing_time_ms=elapsed_ms,
        )

    except Exception as e:
        logger.error(f"Text processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


_STAGE_LABELS = {
    "stt": "STT service temporarily unavailable",
    "llm": "LLM service temporarily unavailable",
    "tts": "TTS service temporarily unavailable",
}


def _classify_pipeline_error(exc: Exception) -> str:
    """Map a raw exception to a short, human-readable service name.

    Prefers the explicit ``PipelineStageError.stage`` when available
    (set by ``process_audio_with_transcript``), and falls back to a
    keyword scan over the error string for plain exceptions.
    """
    if isinstance(exc, PipelineStageError) and exc.stage in _STAGE_LABELS:
        return _STAGE_LABELS[exc.stage]

    text = str(exc).lower()
    if "speech.platform.bing.com" in text or "edge_tts" in text or "tts" in text:
        return _STAGE_LABELS["tts"]
    if "whisper" in text or "transcribe" in text or "stt" in text:
        return _STAGE_LABELS["stt"]
    if "openai" in text or "llm" in text or "agent" in text or "quota" in text:
        return _STAGE_LABELS["llm"]
    return f"Pipeline error: {exc}"


# Bonus: explicitly recognized audio container formats. The actual decoding
# is delegated to soundfile (WAV/FLAC/OGG) or bundled ffmpeg (MP3/M4A/WebM),
# so adding a new container here is generally just a one-line change.
_SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac"}


@app.post("/chat/audio")
async def chat_audio(audio: UploadFile = File(...)):
    """
    Full pipeline endpoint with transcript: upload audio → STT → LLM → TTS.

    Bonus: accepts multiple audio formats — WAV, MP3, OGG, FLAC, M4A,
    WebM, AAC. WAV/FLAC/OGG decode in-process via libsndfile; MP3/M4A/etc.
    fall back to a bundled ``ffmpeg`` binary so no system install is needed.

    Always returns JSON. On success returns ``EnhancedAudioResponse``;
    on failure returns ``ErrorAudioResponse`` (HTTP 200 so the client can
    parse the structured error rather than dealing with raw FastAPI 500
    detail strings).

    Operational HTTP errors (no pipeline / empty upload / unsupported
    format) still use 503/400 so health checks and simple curl users see
    the right status code.
    """
    global pipeline
    start = time.perf_counter()

    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    # Validate format by extension (best-effort – if the client doesn't send
    # a filename we just trust them and let the decoder error out).
    if audio.filename:
        ext = os.path.splitext(audio.filename)[1].lower()
        if ext and ext not in _SUPPORTED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported audio format '{ext}'. "
                    f"Accepted: {', '.join(sorted(_SUPPORTED_AUDIO_EXTS))}"
                ),
            )

    try:
        response_audio, transcript, elapsed_ms = (
            await pipeline.process_audio_with_transcript(audio_bytes)
        )
        b64_audio = base64.b64encode(response_audio).decode("ascii")

        return EnhancedAudioResponse(
            success=True,
            audio_response=b64_audio,
            transcript=TranscriptData(
                user_input=transcript.user_input,
                agent_response=transcript.agent_response,
            ),
            processing_time_ms=elapsed_ms,
            processing_metadata=ProcessingMetadata(
                stt_ms=transcript.stage_timings.get("stt_ms"),
                llm_ms=transcript.stage_timings.get("llm_ms"),
                tts_ms=transcript.stage_timings.get("tts_ms"),
            ),
        ).model_dump()

    except Exception as e:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        reason = _classify_pipeline_error(e)
        logger.error(f"Audio processing failed ({reason}): {e}")

        # Bonus: graceful error recovery.  When the pipeline raises a
        # ``PipelineStageError`` it carries whatever transcript fragments
        # were captured before the failure (e.g. STT succeeded but TTS
        # blew up).  Surface that partial transcript instead of throwing
        # the user back to a fully-null envelope.
        partial = ErrorTranscript()
        if isinstance(e, PipelineStageError):
            partial = ErrorTranscript(
                user_input=e.user_input,
                agent_response=e.agent_response,
            )
            if e.elapsed_ms:
                elapsed_ms = e.elapsed_ms

        return JSONResponse(
            status_code=200,
            content=ErrorAudioResponse(
                success=False,
                error=reason,
                transcript=partial,
                processing_time_ms=elapsed_ms,
            ).model_dump(),
        )


@app.post("/chat/audio/raw")
async def chat_audio_raw(audio: UploadFile = File(...)):
    """
    Legacy endpoint that returns raw MP3 bytes (no transcript).

    Kept for backwards compatibility with older clients and the
    ``curl ... --output response.mp3`` pattern shown in the original README.
    """
    global pipeline

    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    try:
        response_audio = await pipeline.process_audio(audio_bytes)
        return Response(
            content=response_audio,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"},
        )
    except Exception as e:
        logger.error(f"Audio processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/audio/{text}")
async def text_to_audio(text: str):
    """
    Quick TTS test: GET /chat/audio/Hello%20world → downloads MP3.
    """
    global pipeline

    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    if not pipeline.tts:
        raise HTTPException(status_code=503, detail="TTS component not available")

    try:
        audio_bytes = await pipeline.tts.synthesize(text)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=tts_output.mp3"},
        )
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/debug/stt")
async def debug_stt(audio: UploadFile = File(...)):
    """
    Debug endpoint: transcribe an audio file and return the text.

    curl -X POST http://localhost:8000/debug/stt -F "audio=@question.wav"
    """
    global pipeline

    if not pipeline or not pipeline.is_initialized:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    if not pipeline.stt:
        raise HTTPException(status_code=503, detail="STT component not available")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    try:
        transcription = await pipeline.stt.transcribe(audio_bytes)
        return {"transcription": transcription}
    except Exception as e:
        logger.error(f"STT debug failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/voices")
async def debug_voices():
    """List all available Edge TTS voices."""
    global pipeline

    if not pipeline or not pipeline.tts:
        raise HTTPException(status_code=503, detail="TTS component not available")

    try:
        voices = await pipeline.tts.get_available_voices()
        return {"voices": voices, "count": len(voices)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()   # load .env before starting

    uvicorn.run(
        "src.api.server:app",
        host=os.getenv("SERVER_HOST", "0.0.0.0"),
        port=int(os.getenv("SERVER_PORT", "8000")),
        reload=True,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
