"""
Integration tests for the AudioSupportPipeline orchestrator.

Verifies that:
- All three components are wired together correctly.
- ``process_text`` runs the LLM + TTS path.
- ``process_audio`` runs the full STT → LLM → TTS path.
- ``health_check`` reflects component state.
- Error handling propagates failures cleanly.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.pipeline import (
    AudioSupportPipeline,
    PipelineConfig,
    PipelineStageError,
    TranscriptData,
    create_pipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config() -> PipelineConfig:
    return PipelineConfig(
        stt_config={"model": "tiny"},
        llm_config={},
        tts_config={"voice": "en-US-AriaNeural"},
        enable_logging=False,
    )


@pytest.fixture
async def mocked_pipeline(patch_chroma_path):
    """A pipeline whose STT and TTS are mocked, but with a real (RAG-only) LLM agent."""
    pipeline = AudioSupportPipeline(_make_config())

    fake_stt = MagicMock()
    fake_stt.is_ready.return_value = True
    fake_stt.is_initialized = True
    fake_stt.initialize = AsyncMock()
    fake_stt.transcribe = AsyncMock(return_value="What is your return policy?")
    fake_stt.cleanup = AsyncMock()

    fake_tts = MagicMock()
    fake_tts.is_ready.return_value = True
    fake_tts.is_initialized = True
    fake_tts.initialize = AsyncMock()
    fake_tts.synthesize = AsyncMock(return_value=b"FAKE_MP3_BYTES")
    fake_tts.cleanup = AsyncMock()

    with patch("src.pipeline.STTService", return_value=fake_stt), patch(
        "src.pipeline.TTSService", return_value=fake_tts
    ):
        await pipeline.initialize()
        yield pipeline
        await pipeline.cleanup()


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestPipelineInitialization:
    @pytest.mark.asyncio
    async def test_initialize_brings_all_components_up(self, mocked_pipeline):
        assert mocked_pipeline.is_initialized
        assert mocked_pipeline.stt is not None
        assert mocked_pipeline.llm_agent is not None
        assert mocked_pipeline.tts is not None

    @pytest.mark.asyncio
    async def test_initialize_propagates_stt_failure(self, patch_chroma_path):
        pipeline = AudioSupportPipeline(_make_config())

        bad_stt = MagicMock()
        bad_stt.initialize = AsyncMock(side_effect=RuntimeError("stt boom"))
        bad_stt.cleanup = AsyncMock()
        bad_stt.is_ready = MagicMock(return_value=False)

        with patch("src.pipeline.STTService", return_value=bad_stt):
            with pytest.raises(RuntimeError, match="stt boom"):
                await pipeline.initialize()
        assert pipeline.is_initialized is False

    @pytest.mark.asyncio
    async def test_create_pipeline_factory(self, patch_chroma_path):
        fake_stt = MagicMock(
            initialize=AsyncMock(),
            cleanup=AsyncMock(),
            is_ready=MagicMock(return_value=True),
            is_initialized=True,
        )
        fake_tts = MagicMock(
            initialize=AsyncMock(),
            cleanup=AsyncMock(),
            is_ready=MagicMock(return_value=True),
            is_initialized=True,
        )
        with patch("src.pipeline.STTService", return_value=fake_stt), patch(
            "src.pipeline.TTSService", return_value=fake_tts
        ):
            p = await create_pipeline({"model": "tiny"}, {}, {}, enable_logging=False)
            assert p.is_initialized
            await p.cleanup()


# ---------------------------------------------------------------------------
# process_text
# ---------------------------------------------------------------------------


class TestProcessText:
    @pytest.mark.asyncio
    async def test_returns_text_and_audio(self, mocked_pipeline):
        text, audio = await mocked_pipeline.process_text("How do I return an item?")
        assert isinstance(text, str)
        assert text.strip() != ""
        assert audio == b"FAKE_MP3_BYTES"
        # TTS is invoked with the agent's reply.
        mocked_pipeline.tts.synthesize.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_raises_when_pipeline_not_initialized(self):
        pipeline = AudioSupportPipeline(_make_config())
        with pytest.raises(RuntimeError, match="not initialized"):
            await pipeline.process_text("hi")


# ---------------------------------------------------------------------------
# process_audio
# ---------------------------------------------------------------------------


class TestProcessAudio:
    @pytest.mark.asyncio
    async def test_full_round_trip_returns_audio_bytes(self, mocked_pipeline, silent_wav_bytes):
        result = await mocked_pipeline.process_audio(silent_wav_bytes)
        assert result == b"FAKE_MP3_BYTES"
        mocked_pipeline.stt.transcribe.assert_awaited_once()
        mocked_pipeline.tts.synthesize.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_substitutes_placeholder_text_on_empty_transcription(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(return_value="   ")
        result = await mocked_pipeline.process_audio(silent_wav_bytes)
        assert result == b"FAKE_MP3_BYTES"
        # Agent + TTS should still have been called even though STT returned
        # whitespace – the pipeline substitutes a placeholder.
        mocked_pipeline.tts.synthesize.assert_awaited()

    @pytest.mark.asyncio
    async def test_propagates_stt_errors(self, mocked_pipeline, silent_wav_bytes):
        # The transcript-aware pipeline wraps stage failures in
        # PipelineStageError, so the legacy ``process_audio`` wrapper now
        # surfaces that subclass instead of the raw RuntimeError. Either
        # type is acceptable as long as the original message survives.
        mocked_pipeline.stt.transcribe = AsyncMock(side_effect=RuntimeError("decode fail"))
        with pytest.raises(Exception, match="decode fail"):
            await mocked_pipeline.process_audio(silent_wav_bytes)


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------


class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_health_check_reports_all_ready(self, mocked_pipeline):
        health = await mocked_pipeline.health_check()
        assert health["pipeline_initialized"] is True
        assert health["stt_ready"] is True
        assert health["llm_ready"] is True
        assert health["tts_ready"] is True

    @pytest.mark.asyncio
    async def test_health_check_when_uninitialized(self):
        pipeline = AudioSupportPipeline(_make_config())
        health = await pipeline.health_check()
        assert health["pipeline_initialized"] is False
        assert health["stt_ready"] is False
        assert health["llm_ready"] is False
        assert health["tts_ready"] is False


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


class TestPipelineCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_calls_each_component(self, mocked_pipeline):
        stt_cleanup = mocked_pipeline.stt.cleanup
        tts_cleanup = mocked_pipeline.tts.cleanup
        await mocked_pipeline.cleanup()
        stt_cleanup.assert_awaited()
        tts_cleanup.assert_awaited()
        assert mocked_pipeline.is_initialized is False


# ---------------------------------------------------------------------------
# Mid-session enhancement: transcript + timing
# ---------------------------------------------------------------------------


class TestTranscriptDataDataclass:
    def test_create_transcript_data_static_helper(self):
        td = AudioSupportPipeline._create_transcript_data(
            user_input="hello",
            agent_response="hi there",
            stage_timings={"stt_ms": 100, "llm_ms": 800, "tts_ms": 200},
        )
        assert isinstance(td, TranscriptData)
        assert td.user_input == "hello"
        assert td.agent_response == "hi there"
        assert td.stage_timings == {"stt_ms": 100, "llm_ms": 800, "tts_ms": 200}

    def test_to_public_dict_strips_timings(self):
        td = TranscriptData(
            user_input="q", agent_response="a", stage_timings={"stt_ms": 1}
        )
        assert td.to_public_dict() == {"user_input": "q", "agent_response": "a"}


class TestProcessAudioWithTranscript:
    @pytest.mark.asyncio
    async def test_returns_audio_transcript_and_timing(
        self, mocked_pipeline, silent_wav_bytes
    ):
        audio, transcript, elapsed = await mocked_pipeline.process_audio_with_transcript(
            silent_wav_bytes
        )

        assert audio == b"FAKE_MP3_BYTES"
        assert isinstance(transcript, TranscriptData)
        # The mocked STT always returns the same canned phrase.
        assert transcript.user_input == "What is your return policy?"
        assert transcript.agent_response, "agent_response must not be empty"
        # All three stage timings must be captured (even if zero).
        assert "stt_ms" in transcript.stage_timings
        assert "llm_ms" in transcript.stage_timings
        assert "tts_ms" in transcript.stage_timings
        assert elapsed >= 0
        # Total should be at least the sum of the per-stage times.
        assert elapsed + 5 >= sum(transcript.stage_timings.values())

    @pytest.mark.asyncio
    async def test_transcript_user_input_matches_stt_output(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(return_value="custom transcription")
        _audio, transcript, _t = await mocked_pipeline.process_audio_with_transcript(
            silent_wav_bytes
        )
        assert transcript.user_input == "custom transcription"

    @pytest.mark.asyncio
    async def test_substitutes_placeholder_for_empty_transcription(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(return_value="   ")
        _audio, transcript, _t = await mocked_pipeline.process_audio_with_transcript(
            silent_wav_bytes
        )
        # Pipeline should fall back to a placeholder so the LLM still gets
        # something useful, and the transcript should reflect that.
        assert transcript.user_input.strip() != ""

    @pytest.mark.asyncio
    async def test_raises_when_pipeline_not_initialized(self):
        pipeline = AudioSupportPipeline(_make_config())
        with pytest.raises(RuntimeError, match="not initialized"):
            await pipeline.process_audio_with_transcript(b"x")

    @pytest.mark.asyncio
    async def test_propagates_stt_failure(self, mocked_pipeline, silent_wav_bytes):
        # process_audio_with_transcript wraps stage failures in
        # PipelineStageError; the original message must still be visible.
        mocked_pipeline.stt.transcribe = AsyncMock(side_effect=RuntimeError("stt boom"))
        with pytest.raises(Exception, match="stt boom"):
            await mocked_pipeline.process_audio_with_transcript(silent_wav_bytes)


class TestProcessTextWithTiming:
    @pytest.mark.asyncio
    async def test_returns_text_audio_and_timing(self, mocked_pipeline):
        text, audio, elapsed = await mocked_pipeline.process_text_with_timing(
            "What is your return policy?"
        )
        assert isinstance(text, str) and text.strip()
        assert audio == b"FAKE_MP3_BYTES"
        assert elapsed >= 0

    @pytest.mark.asyncio
    async def test_raises_when_pipeline_not_initialized(self):
        pipeline = AudioSupportPipeline(_make_config())
        with pytest.raises(RuntimeError, match="not initialized"):
            await pipeline.process_text_with_timing("hi")


class TestBackwardsCompatibilityWrappers:
    """Legacy ``process_audio`` / ``process_text`` wrappers must keep working."""

    @pytest.mark.asyncio
    async def test_process_audio_still_returns_bytes(
        self, mocked_pipeline, silent_wav_bytes
    ):
        result = await mocked_pipeline.process_audio(silent_wav_bytes)
        assert result == b"FAKE_MP3_BYTES"

    @pytest.mark.asyncio
    async def test_process_text_still_returns_text_audio_tuple(self, mocked_pipeline):
        text, audio = await mocked_pipeline.process_text("hi")
        assert isinstance(text, str)
        assert audio == b"FAKE_MP3_BYTES"


# ---------------------------------------------------------------------------
# Mid-session rubric: Response Consistency
# (Audio path agent_response must equal text path response_text for the
# same query, since both go through the same LLM agent.)
# ---------------------------------------------------------------------------


class TestResponseConsistency:
    @pytest.mark.asyncio
    async def test_audio_and_text_responses_match_for_same_query(
        self, mocked_pipeline, silent_wav_bytes
    ):
        """
        With STT mocked to return a fixed phrase, the LLM agent should
        produce the same answer whether we call it through ``/chat/audio``
        (process_audio_with_transcript) or ``/chat/text`` (process_text).
        """
        question = "What is your return policy?"
        mocked_pipeline.stt.transcribe = AsyncMock(return_value=question)

        # Audio path
        _audio, transcript, _ms = await mocked_pipeline.process_audio_with_transcript(
            silent_wav_bytes
        )
        # Text path
        text_reply, _audio2, _ms2 = await mocked_pipeline.process_text_with_timing(
            question
        )

        # The agent is deterministic for a given query in this test setup
        # (same RAG store, no LLM key → RAG-only deterministic path), so
        # the two responses should be byte-identical.
        assert transcript.user_input == question
        assert transcript.agent_response == text_reply, (
            "Audio-path agent_response must equal text-path response for the "
            "same query (response consistency rubric)."
        )


# ---------------------------------------------------------------------------
# Bonus: PipelineStageError carries partial transcript for graceful recovery
# ---------------------------------------------------------------------------


class TestPipelineStageError:
    @pytest.mark.asyncio
    async def test_stt_failure_yields_pipeline_stage_error_no_transcript(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(side_effect=RuntimeError("stt boom"))
        with pytest.raises(PipelineStageError) as exc_info:
            await mocked_pipeline.process_audio_with_transcript(silent_wav_bytes)
        err = exc_info.value
        assert err.stage == "stt"
        assert err.user_input is None
        assert err.agent_response is None
        assert "stt_ms" in err.stage_timings
        assert err.elapsed_ms >= 0

    @pytest.mark.asyncio
    async def test_llm_failure_preserves_user_input(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(return_value="how do I return?")
        mocked_pipeline.llm_agent.process_query = AsyncMock(
            side_effect=RuntimeError("llm exploded")
        )
        with pytest.raises(PipelineStageError) as exc_info:
            await mocked_pipeline.process_audio_with_transcript(silent_wav_bytes)
        err = exc_info.value
        assert err.stage == "llm"
        assert err.user_input == "how do I return?"   # recovered!
        assert err.agent_response is None
        assert "stt_ms" in err.stage_timings and "llm_ms" in err.stage_timings

    @pytest.mark.asyncio
    async def test_tts_failure_preserves_user_input_and_agent_response(
        self, mocked_pipeline, silent_wav_bytes
    ):
        mocked_pipeline.stt.transcribe = AsyncMock(return_value="how do I return?")
        mocked_pipeline.tts.synthesize = AsyncMock(side_effect=RuntimeError("tts boom"))
        with pytest.raises(PipelineStageError) as exc_info:
            await mocked_pipeline.process_audio_with_transcript(silent_wav_bytes)
        err = exc_info.value
        assert err.stage == "tts"
        assert err.user_input == "how do I return?"
        # agent_response will be whatever the (RAG-only) agent generated,
        # which should be a non-empty string.
        assert isinstance(err.agent_response, str) and err.agent_response.strip()
        assert "tts_ms" in err.stage_timings
