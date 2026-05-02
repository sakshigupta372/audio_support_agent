"""
Tests for the Speech-to-Text (STT) component.

Covers:
- Abstract base class contract.
- Service initialization with mocked Whisper.
- Edge cases: empty audio, not initialized, model load failure.
- In-process audio decoding (no ffmpeg subprocess required).
- Cleanup semantics.
- A real end-to-end transcription is exercised in the integration suite.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.stt.base_stt import BaseSTT, STTService, _ensure_ffmpeg_on_path


# ---------------------------------------------------------------------------
# BaseSTT contract
# ---------------------------------------------------------------------------


class TestBaseSTT:
    """Sanity checks for the abstract STT base class."""

    def test_base_stt_is_abstract(self):
        with pytest.raises(TypeError):
            BaseSTT()  # type: ignore[abstract]

    def test_subclass_must_implement_all_abstract_methods(self):
        class Incomplete(BaseSTT):
            async def initialize(self):
                return None

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_subclass_initial_state(self):
        class Concrete(BaseSTT):
            async def initialize(self):
                pass

            async def transcribe(self, audio_bytes, **kwargs):
                return ""

            async def cleanup(self):
                pass

        cfg = {"model": "tiny"}
        stt = Concrete(cfg)
        assert stt.config == cfg
        assert stt.is_initialized is False
        assert stt.is_ready() is False


# ---------------------------------------------------------------------------
# STTService – unit tests with mocks
# ---------------------------------------------------------------------------


class TestSTTServiceInitialization:
    """Initialization paths for STTService."""

    def test_constructor_defaults(self):
        stt = STTService()
        assert stt.config == {}
        assert stt.client is None
        assert stt.is_initialized is False

    def test_constructor_stores_config(self):
        cfg = {"model": "tiny", "language": "en"}
        stt = STTService(cfg)
        assert stt.config == cfg

    @pytest.mark.asyncio
    async def test_initialize_loads_model(self):
        """A successful initialize() loads a Whisper model and flips the ready flag."""
        mock_model = MagicMock(name="whisper_model")
        with patch("whisper.load_model", return_value=mock_model) as load_model:
            stt = STTService({"model": "tiny"})
            await stt.initialize()

            load_model.assert_called_once_with("tiny")
            assert stt.client is mock_model
            assert stt._model_name == "tiny"
            assert stt.is_initialized is True
            assert stt.is_ready() is True

    @pytest.mark.asyncio
    async def test_initialize_defaults_to_base_model(self):
        with patch("whisper.load_model", return_value=MagicMock()) as load_model:
            stt = STTService({})
            await stt.initialize()
            load_model.assert_called_once_with("base")

    @pytest.mark.asyncio
    async def test_initialize_propagates_load_failure(self):
        with patch("whisper.load_model", side_effect=RuntimeError("boom")):
            stt = STTService({"model": "tiny"})
            with pytest.raises(RuntimeError, match="boom"):
                await stt.initialize()
            assert stt.is_initialized is False


# ---------------------------------------------------------------------------
# STTService – transcription edge cases
# ---------------------------------------------------------------------------


class TestSTTServiceTranscribeErrors:
    """Edge-case inputs to transcribe()."""

    @pytest.mark.asyncio
    async def test_transcribe_when_not_initialized_raises(self):
        stt = STTService({"model": "tiny"})
        with pytest.raises(RuntimeError, match="not initialized"):
            await stt.transcribe(b"fake")

    @pytest.mark.asyncio
    async def test_transcribe_empty_bytes_raises_value_error(self):
        stt = STTService({"model": "tiny"})
        stt.client = MagicMock()
        stt.is_initialized = True
        with pytest.raises(ValueError, match="must not be empty"):
            await stt.transcribe(b"")

    @pytest.mark.asyncio
    async def test_transcribe_in_process_path_passes_numpy_array(self, silent_wav_bytes):
        """When the audio is decodable by soundfile, Whisper receives a numpy
        array directly (no temp file, no ffmpeg subprocess)."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "  hello  "}

        stt = STTService({"model": "tiny"})
        stt.client = mock_model
        stt.is_initialized = True

        result = await stt.transcribe(silent_wav_bytes)

        assert result == "hello"
        mock_model.transcribe.assert_called_once()
        passed_arg = mock_model.transcribe.call_args.args[0]
        assert hasattr(passed_arg, "dtype"), "should pass a numpy array, not a path"

    @pytest.mark.asyncio
    async def test_transcribe_falls_back_to_temp_file_for_undecodable_bytes(self):
        """When soundfile cannot decode the bytes, we should hand them to
        Whisper via a temp file (which then uses ffmpeg)."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "fallback ok"}

        stt = STTService({"model": "tiny"})
        stt.client = mock_model
        stt.is_initialized = True

        # Random bytes – not a valid audio container.
        result = await stt.transcribe(b"\x00\x01\x02\x03not audio")

        assert result == "fallback ok"
        mock_model.transcribe.assert_called_once()
        passed_arg = mock_model.transcribe.call_args.args[0]
        assert isinstance(passed_arg, str), "fallback should pass a file path"

    @pytest.mark.asyncio
    async def test_transcribe_forwards_language_kwarg(self, silent_wav_bytes):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "bonjour"}

        stt = STTService({"model": "tiny"})
        stt.client = mock_model
        stt.is_initialized = True

        await stt.transcribe(silent_wav_bytes, language="fr")

        kwargs = mock_model.transcribe.call_args.kwargs
        assert kwargs.get("language") == "fr"

    @pytest.mark.asyncio
    async def test_transcribe_returns_empty_string_for_silence(self, silent_wav_bytes):
        """Whisper typically returns an empty string for pure silence; ensure
        we don't blow up and we strip whitespace correctly."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "   "}

        stt = STTService({"model": "tiny"})
        stt.client = mock_model
        stt.is_initialized = True

        result = await stt.transcribe(silent_wav_bytes)
        assert result == ""


# ---------------------------------------------------------------------------
# STTService – cleanup
# ---------------------------------------------------------------------------


class TestSTTServiceCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_resets_state(self):
        stt = STTService({"model": "tiny"})
        stt.client = MagicMock()
        stt.is_initialized = True

        await stt.cleanup()

        assert stt.client is None
        assert stt.is_initialized is False
        assert stt.is_ready() is False


# ---------------------------------------------------------------------------
# ffmpeg helper
# ---------------------------------------------------------------------------


class TestFFmpegHelper:
    def test_ensure_ffmpeg_on_path_does_not_raise(self):
        # Should be a no-op or set PATH; never raise regardless of system state.
        _ensure_ffmpeg_on_path()

    def test_ensure_ffmpeg_uses_imageio_binary_when_system_missing(self, monkeypatch):
        import shutil

        monkeypatch.setattr(shutil, "which", lambda _: None)

        called = {}

        class FakeImageioFFmpeg:
            @staticmethod
            def get_ffmpeg_exe():
                called["yes"] = True
                return r"C:\fake\ffmpeg\ffmpeg.exe"

        monkeypatch.setitem(__import__("sys").modules, "imageio_ffmpeg", FakeImageioFFmpeg)
        original_path = __import__("os").environ.get("PATH", "")

        _ensure_ffmpeg_on_path()

        assert called.get("yes") is True
        assert r"C:\fake\ffmpeg" in __import__("os").environ.get("PATH", "")
        # restore
        __import__("os").environ["PATH"] = original_path


# ---------------------------------------------------------------------------
# Integration – real Whisper end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestSTTServiceIntegration:
    """
    Loads a real Whisper model and transcribes a synthesized audio clip.

    Skipped by default because the 'tiny' model download is ~72 MB and
    transcription takes a few seconds on CPU.
    """

    @pytest.mark.asyncio
    async def test_real_transcription_round_trip(self):
        import edge_tts

        stt = STTService({"model": "tiny"})
        await stt.initialize()
        try:
            # Synthesize a known phrase, then transcribe it.
            communicate = edge_tts.Communicate(
                "Customer support agent test phrase.", "en-US-AriaNeural"
            )
            audio = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
            assert audio, "TTS produced no audio"

            text = await stt.transcribe(audio)
            assert isinstance(text, str)
            # Whisper-tiny often differs in exact wording; just check key words.
            lowered = text.lower()
            assert "customer" in lowered or "support" in lowered or "test" in lowered
        finally:
            await stt.cleanup()
