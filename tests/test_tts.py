"""
Tests for the Text-to-Speech (TTS) component.

Covers the Edge-TTS implementation:
- Abstract base contract.
- Initialization with the configured voice.
- Edge cases: empty text, not initialized, network errors.
- The streaming and ``get_available_voices`` helpers.
- A real synthesis round-trip in the integration suite.
"""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.tts.base_tts import BaseTTS, TTSService


# ---------------------------------------------------------------------------
# BaseTTS contract
# ---------------------------------------------------------------------------


class TestBaseTTS:
    def test_base_tts_is_abstract(self):
        with pytest.raises(TypeError):
            BaseTTS()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeCommunicate:
    """Async iterator that mimics ``edge_tts.Communicate.stream()``."""

    def __init__(self, chunks):
        self._chunks = chunks

    def stream(self):
        async def _gen():
            for c in self._chunks:
                yield c

        return _gen()


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestTTSServiceInitialization:
    def test_constructor_defaults(self):
        tts = TTSService()
        assert tts.config == {}
        assert tts.is_initialized is False
        assert tts.voice is None

    @pytest.mark.asyncio
    async def test_initialize_sets_voice_from_config(self):
        tts = TTSService({"voice": "en-GB-SoniaNeural"})
        await tts.initialize()
        assert tts.voice == "en-GB-SoniaNeural"
        assert tts.is_initialized is True
        assert tts.is_ready() is True

    @pytest.mark.asyncio
    async def test_initialize_defaults_to_aria(self):
        tts = TTSService({})
        await tts.initialize()
        assert tts.voice == "en-US-AriaNeural"


# ---------------------------------------------------------------------------
# Synthesize – edge cases (with mocks, no network)
# ---------------------------------------------------------------------------


class TestTTSServiceSynthesizeErrors:
    @pytest.mark.asyncio
    async def test_synthesize_when_not_initialized_raises(self):
        tts = TTSService({})
        with pytest.raises(RuntimeError, match="not initialized"):
            await tts.synthesize("hello")

    @pytest.mark.asyncio
    async def test_synthesize_empty_text_raises(self):
        tts = TTSService({})
        await tts.initialize()
        with pytest.raises(ValueError, match="empty"):
            await tts.synthesize("")

    @pytest.mark.asyncio
    async def test_synthesize_whitespace_text_raises(self):
        tts = TTSService({})
        await tts.initialize()
        with pytest.raises(ValueError, match="empty"):
            await tts.synthesize("   \t\n  ")

    @pytest.mark.asyncio
    async def test_synthesize_returns_audio_bytes(self):
        tts = TTSService({})
        await tts.initialize()

        chunks = [
            {"type": "audio", "data": b"\xff\xfb"},
            {"type": "audio", "data": b"\x90\x44"},
            {"type": "WordBoundary"},  # non-audio chunk should be ignored
        ]
        with patch("edge_tts.Communicate", return_value=_FakeCommunicate(chunks)):
            out = await tts.synthesize("hello world")
        assert out == b"\xff\xfb\x90\x44"

    @pytest.mark.asyncio
    async def test_synthesize_raises_when_no_audio_returned(self):
        tts = TTSService({})
        await tts.initialize()

        with patch("edge_tts.Communicate", return_value=_FakeCommunicate([])):
            with pytest.raises(RuntimeError, match="empty audio"):
                await tts.synthesize("hello")

    @pytest.mark.asyncio
    async def test_synthesize_voice_kwarg_overrides_default(self):
        tts = TTSService({"voice": "en-US-AriaNeural"})
        await tts.initialize()

        captured = {}

        def _capture(text, voice):
            captured["voice"] = voice
            return _FakeCommunicate([{"type": "audio", "data": b"x"}])

        with patch("edge_tts.Communicate", side_effect=_capture):
            await tts.synthesize("hi", voice="en-GB-SoniaNeural")
        assert captured["voice"] == "en-GB-SoniaNeural"


# ---------------------------------------------------------------------------
# Streaming wrapper
# ---------------------------------------------------------------------------


class TestTTSServiceStream:
    @pytest.mark.asyncio
    async def test_synthesize_stream_returns_seekable_buffer(self):
        tts = TTSService({})
        await tts.initialize()

        chunks = [{"type": "audio", "data": b"abc"}, {"type": "audio", "data": b"def"}]
        with patch("edge_tts.Communicate", return_value=_FakeCommunicate(chunks)):
            buf = await tts.synthesize_stream("hello")

        assert isinstance(buf, io.BytesIO)
        assert buf.tell() == 0
        assert buf.read() == b"abcdef"

    @pytest.mark.asyncio
    async def test_synthesize_stream_requires_initialization(self):
        tts = TTSService({})
        with pytest.raises(RuntimeError, match="not initialized"):
            await tts.synthesize_stream("hello")


# ---------------------------------------------------------------------------
# Voice catalogue
# ---------------------------------------------------------------------------


class TestVoiceCatalog:
    @pytest.mark.asyncio
    async def test_get_available_voices_normalizes_entries(self):
        tts = TTSService({})
        await tts.initialize()

        fake_voices = [
            {
                "ShortName": "en-US-AriaNeural",
                "FriendlyName": "Aria (Female)",
                "Locale": "en-US",
                "Gender": "Female",
            },
            {
                "ShortName": "en-GB-SoniaNeural",
                "FriendlyName": "Sonia (Female)",
                "Locale": "en-GB",
                "Gender": "Female",
            },
        ]
        with patch("edge_tts.list_voices", new=AsyncMock(return_value=fake_voices)):
            voices = await tts.get_available_voices()

        assert len(voices) == 2
        assert voices[0]["voice_id"] == "en-US-AriaNeural"
        assert voices[0]["name"] == "Aria (Female)"
        assert voices[1]["locale"] == "en-GB"

    @pytest.mark.asyncio
    async def test_get_available_voices_returns_empty_on_error(self):
        tts = TTSService({})
        await tts.initialize()

        with patch("edge_tts.list_voices", new=AsyncMock(side_effect=RuntimeError("net"))):
            voices = await tts.get_available_voices()
        assert voices == []


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


class TestTTSServiceCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_resets_state(self):
        tts = TTSService({})
        await tts.initialize()
        assert tts.is_ready() is True

        await tts.cleanup()

        assert tts.client is None
        assert tts.is_initialized is False
        assert tts.is_ready() is False


# ---------------------------------------------------------------------------
# Integration – real Edge TTS network call
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestTTSServiceIntegration:
    @pytest.mark.asyncio
    async def test_real_synthesis_returns_mp3(self):
        tts = TTSService({"voice": "en-US-AriaNeural"})
        await tts.initialize()
        try:
            audio = await tts.synthesize("Hello there.")
            # Edge TTS returns MP3 frames; the magic header for MPEG audio is
            # either 'ID3' or one of 0xFFE/0xFFF.
            assert isinstance(audio, bytes)
            assert len(audio) > 1000
            head = audio[:3]
            assert head.startswith(b"ID3") or audio[0] == 0xFF
        finally:
            await tts.cleanup()
