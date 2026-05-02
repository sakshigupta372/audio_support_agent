"""
Tests for the FastAPI server.

Each test uses a fully-mocked pipeline so the suite never touches the network
or downloads any models. The startup event is replaced so the global
``pipeline`` is set directly to a stub that mimics ``AudioSupportPipeline``.
"""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import src.api.server as server_module
from src.pipeline import PipelineStageError, TranscriptData


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _build_fake_pipeline() -> MagicMock:
    """Stub pipeline that satisfies every method the API touches."""
    fake = MagicMock(name="pipeline")
    fake.is_initialized = True

    fake.process_text = AsyncMock(return_value=("Mocked agent reply.", b"FAKE_MP3"))
    fake.process_text_with_timing = AsyncMock(
        return_value=("Mocked agent reply.", b"FAKE_MP3", 1234)
    )
    fake.process_audio = AsyncMock(return_value=b"FAKE_MP3_RESPONSE")
    fake.process_audio_with_transcript = AsyncMock(
        return_value=(
            b"FAKE_MP3_RESPONSE",
            TranscriptData(
                user_input="hello world",
                agent_response="Mocked agent reply.",
                stage_timings={"stt_ms": 100, "llm_ms": 800, "tts_ms": 200},
            ),
            1234,
        )
    )

    fake.stt = MagicMock(transcribe=AsyncMock(return_value="hello world"))
    fake.tts = MagicMock(
        synthesize=AsyncMock(return_value=b"FAKE_TTS_OUT"),
        get_available_voices=AsyncMock(
            return_value=[{"voice_id": "en-US-AriaNeural", "name": "Aria"}]
        ),
    )
    fake.health_check = AsyncMock(
        return_value={
            "pipeline_initialized": True,
            "stt_ready": True,
            "llm_ready": True,
            "tts_ready": True,
        }
    )
    fake.cleanup = AsyncMock()
    return fake


@pytest.fixture
def client(monkeypatch):
    """A TestClient with a healthy mocked pipeline injected.

    We replace ``create_pipeline`` so the FastAPI startup event doesn't
    actually download Whisper or open ChromaDB during the test session.
    """
    fake = _build_fake_pipeline()

    async def _fake_create_pipeline(*_args, **_kwargs):
        return fake

    monkeypatch.setattr(server_module, "create_pipeline", _fake_create_pipeline)
    server_module.pipeline = None

    with TestClient(server_module.app) as c:
        # Startup hook ran inside the with-block and set pipeline = fake.
        # Make sure that's the case in case of any future re-arrangements.
        server_module.pipeline = fake
        yield c
    server_module.pipeline = None


@pytest.fixture
def client_without_pipeline(monkeypatch):
    """A TestClient where the pipeline is None (simulates init failure)."""

    async def _failing_create_pipeline(*_args, **_kwargs):
        raise RuntimeError("simulated init failure")

    monkeypatch.setattr(server_module, "create_pipeline", _failing_create_pipeline)
    server_module.pipeline = None
    with TestClient(server_module.app) as c:
        server_module.pipeline = None
        yield c


# ---------------------------------------------------------------------------
# Root + health
# ---------------------------------------------------------------------------


class TestRootAndHealth:
    def test_root_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        body = r.json()
        assert "message" in body
        assert body.get("docs") == "/docs"

    def test_health_when_all_components_ready(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "healthy"
        assert body["components"]["stt_ready"] is True
        assert body["components"]["llm_ready"] is True
        assert body["components"]["tts_ready"] is True

    def test_health_when_pipeline_missing(self, client_without_pipeline):
        r = client_without_pipeline.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "unhealthy"
        assert all(v is False for v in body["components"].values())


# ---------------------------------------------------------------------------
# /chat/text
# ---------------------------------------------------------------------------


class TestChatText:
    def test_returns_response_text(self, client):
        r = client.post("/chat/text", json={"text": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["response_text"] == "Mocked agent reply."
        assert body["audio_available"] is True
        assert body["processing_time_ms"] >= 0

    def test_rejects_empty_text(self, client):
        r = client.post("/chat/text", json={"text": "   "})
        assert r.status_code == 400

    def test_returns_503_without_pipeline(self, client_without_pipeline):
        r = client_without_pipeline.post("/chat/text", json={"text": "hi"})
        assert r.status_code == 503

    def test_propagates_pipeline_errors_as_500(self, client):
        server_module.pipeline.process_text = AsyncMock(side_effect=RuntimeError("boom"))
        r = client.post("/chat/text", json={"text": "hi"})
        assert r.status_code == 500
        assert "boom" in r.json()["detail"]


# ---------------------------------------------------------------------------
# /chat/audio + /chat/audio/{text}
# ---------------------------------------------------------------------------


class TestChatAudio:
    """Mid-session enhancement: ``/chat/audio`` now returns JSON with transcript."""

    def test_returns_json_with_transcript_and_audio(self, client, silent_wav_bytes):
        files = {"audio": ("test.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)

        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        body = r.json()

        # All required top-level keys per the spec.
        assert body["success"] is True
        assert "audio_response" in body
        assert "transcript" in body
        assert "processing_time_ms" in body

        # Transcript shape.
        assert body["transcript"]["user_input"] == "hello world"
        assert body["transcript"]["agent_response"] == "Mocked agent reply."

    def test_audio_response_is_valid_base64(self, client, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        decoded = base64.b64decode(body["audio_response"])
        assert decoded == b"FAKE_MP3_RESPONSE"

    def test_processing_time_is_returned(self, client, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert isinstance(body["processing_time_ms"], int)
        assert body["processing_time_ms"] >= 0

    def test_processing_metadata_includes_per_stage_timings(self, client, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        meta = body.get("processing_metadata") or {}
        assert meta.get("stt_ms") == 100
        assert meta.get("llm_ms") == 800
        assert meta.get("tts_ms") == 200

    def test_rejects_empty_upload(self, client):
        files = {"audio": ("empty.wav", b"", "audio/wav")}
        r = client.post("/chat/audio", files=files)
        assert r.status_code == 400

    def test_returns_503_without_pipeline(self, client_without_pipeline, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client_without_pipeline.post("/chat/audio", files=files)
        assert r.status_code == 503

    def test_text_to_audio_get(self, client):
        r = client.get("/chat/audio/Hello%20world")
        assert r.status_code == 200
        assert r.content == b"FAKE_TTS_OUT"

    def test_pipeline_failure_returns_structured_error_envelope(self, client, silent_wav_bytes):
        """
        Per ``mid_session_requirements/example_responses.json``, a pipeline
        failure must yield a JSON body with:
            success=false, error=<reason>, transcript={user_input: null,
            agent_response: null}, processing_time_ms=<int>
        """
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=RuntimeError("Whisper transcribe blew up")
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)

        assert r.status_code == 200
        body = r.json()
        assert body["success"] is False
        assert "error" in body and isinstance(body["error"], str)
        # Whisper-flavoured failure should be classified as STT.
        assert "STT" in body["error"] or "Whisper" in body["error"]
        assert body["transcript"] == {"user_input": None, "agent_response": None}
        assert isinstance(body["processing_time_ms"], int)
        assert body["processing_time_ms"] >= 0

    def test_tts_failure_classified_as_tts(self, client, silent_wav_bytes):
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=RuntimeError(
                "Cannot connect to host speech.platform.bing.com:443 [getaddrinfo failed]"
            )
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert body["success"] is False
        assert "TTS" in body["error"]

    def test_llm_failure_classified_as_llm(self, client, silent_wav_bytes):
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=RuntimeError("OpenAI quota exceeded")
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert body["success"] is False
        assert "LLM" in body["error"]

    # ----- Bonus: graceful error recovery via PipelineStageError ----------

    def test_pipeline_stage_error_stt_uses_stage_label(self, client, silent_wav_bytes):
        """When PipelineStageError(stage='stt') is raised, the envelope is
        labelled as STT regardless of the message text."""
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=PipelineStageError(
                stage="stt",
                message="transcription_failure_xyz",  # deliberately neutral
                user_input=None,
                agent_response=None,
                stage_timings={"stt_ms": 50},
                elapsed_ms=55,
            )
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert body["success"] is False
        assert "STT" in body["error"]
        assert body["transcript"] == {"user_input": None, "agent_response": None}

    def test_pipeline_stage_error_llm_preserves_user_input(self, client, silent_wav_bytes):
        """When LLM fails after STT succeeded, user_input must survive."""
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=PipelineStageError(
                stage="llm",
                message="quota",
                user_input="how do I return an item?",
                agent_response=None,
                stage_timings={"stt_ms": 30, "llm_ms": 10},
                elapsed_ms=42,
            )
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert body["success"] is False
        assert "LLM" in body["error"]
        assert body["transcript"]["user_input"] == "how do I return an item?"
        assert body["transcript"]["agent_response"] is None
        assert body["processing_time_ms"] == 42

    def test_pipeline_stage_error_tts_preserves_full_transcript(self, client, silent_wav_bytes):
        """When TTS fails after LLM succeeded, the full transcript must survive."""
        server_module.pipeline.process_audio_with_transcript = AsyncMock(
            side_effect=PipelineStageError(
                stage="tts",
                message="bing.com unreachable",
                user_input="how do I return?",
                agent_response="You can return within 30 days.",
                stage_timings={"stt_ms": 30, "llm_ms": 800, "tts_ms": 5},
                elapsed_ms=840,
            )
        )
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio", files=files)
        body = r.json()
        assert body["success"] is False
        assert "TTS" in body["error"]
        assert body["transcript"]["user_input"] == "how do I return?"
        assert body["transcript"]["agent_response"] == "You can return within 30 days."

    # ----- Bonus: multi-format upload (WAV/MP3/M4A) -----------------------

    @pytest.mark.parametrize(
        "filename,mime",
        [
            ("clip.wav", "audio/wav"),
            ("clip.mp3", "audio/mpeg"),
            ("clip.m4a", "audio/mp4"),
            ("clip.ogg", "audio/ogg"),
            ("clip.flac", "audio/flac"),
        ],
    )
    def test_chat_audio_accepts_supported_formats(self, client, silent_wav_bytes, filename, mime):
        """All advertised audio formats reach the pipeline (no 400 at the API layer)."""
        files = {"audio": (filename, silent_wav_bytes, mime)}
        r = client.post("/chat/audio", files=files)
        # Pipeline is mocked, so success regardless of actual codec.
        assert r.status_code == 200
        assert r.json()["success"] is True

    def test_chat_audio_rejects_unsupported_format(self, client, silent_wav_bytes):
        files = {"audio": ("clip.exe", silent_wav_bytes, "application/octet-stream")}
        r = client.post("/chat/audio", files=files)
        assert r.status_code == 400
        assert "Unsupported audio format" in r.json()["detail"]


class TestChatAudioRawLegacy:
    """Backwards-compatible raw-bytes endpoint."""

    def test_raw_endpoint_returns_audio_bytes(self, client, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/chat/audio/raw", files=files)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("audio/")
        assert r.content == b"FAKE_MP3_RESPONSE"

    def test_raw_endpoint_rejects_empty_upload(self, client):
        files = {"audio": ("empty.wav", b"", "audio/wav")}
        r = client.post("/chat/audio/raw", files=files)
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# /debug/* endpoints
# ---------------------------------------------------------------------------


class TestDebugEndpoints:
    def test_debug_stt_returns_transcription(self, client, silent_wav_bytes):
        files = {"audio": ("t.wav", silent_wav_bytes, "audio/wav")}
        r = client.post("/debug/stt", files=files)
        assert r.status_code == 200
        assert r.json() == {"transcription": "hello world"}

    def test_debug_stt_rejects_empty_upload(self, client):
        files = {"audio": ("empty.wav", b"", "audio/wav")}
        r = client.post("/debug/stt", files=files)
        assert r.status_code == 400

    def test_debug_voices_lists_voices(self, client):
        r = client.get("/debug/voices")
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 1
        assert body["voices"][0]["voice_id"] == "en-US-AriaNeural"
