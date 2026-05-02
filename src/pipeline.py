"""
Audio Customer Support Agent Pipeline

Orchestrates the complete STT → LLM → TTS flow.
"""

import asyncio
import logging
import time
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, asdict, field

from src.stt.base_stt import BaseSTT, STTService
from src.llm.agent import BaseAgent, CustomerSupportAgent
from src.tts.base_tts import BaseTTS, TTSService


@dataclass
class PipelineConfig:
    """Configuration for the audio support pipeline."""
    stt_config: Dict[str, Any]
    llm_config: Dict[str, Any]
    tts_config: Dict[str, Any]
    enable_logging: bool = True


@dataclass
class TranscriptData:
    """
    Structured transcript captured during a single audio interaction.

    Required fields match the assignment's mid-session spec; the optional
    ``stage_timings`` field exposes per-stage latency for debugging without
    breaking the simple shape promised by ``EnhancedAudioResponse``.
    """

    user_input: str
    agent_response: str
    stage_timings: Dict[str, int] = field(default_factory=dict)

    def to_public_dict(self) -> Dict[str, str]:
        """The minimal dict shape used in the public JSON API."""
        return {"user_input": self.user_input, "agent_response": self.agent_response}


class PipelineStageError(Exception):
    """
    Raised by ``process_audio_with_transcript`` when a single stage fails.

    Carries everything the caller (e.g. the FastAPI error envelope) needs to
    return a *partial* transcript instead of throwing the user back to a bare
    500 error. ``user_input`` will be set if STT had already finished, and
    ``agent_response`` will be set if the LLM had also finished.

    Bonus: this is the foundation of the "Error Recovery: graceful handling
    when transcript generation fails" bonus challenge.
    """

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        user_input: Optional[str] = None,
        agent_response: Optional[str] = None,
        stage_timings: Optional[Dict[str, int]] = None,
        elapsed_ms: int = 0,
        cause: Optional[BaseException] = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.user_input = user_input
        self.agent_response = agent_response
        self.stage_timings = stage_timings or {}
        self.elapsed_ms = elapsed_ms
        self.cause = cause


class AudioSupportPipeline:
    """
    Main pipeline: STT → LLM Agent (with RAG) → TTS.

    Usage:
        config = PipelineConfig(stt_config={...}, llm_config={...}, tts_config={...})
        pipeline = AudioSupportPipeline(config)
        await pipeline.initialize()

        # Full audio round-trip
        response_audio = await pipeline.process_audio(audio_bytes)

        # Text-only (skips STT)
        text, audio = await pipeline.process_text("What is your return policy?")

        await pipeline.cleanup()
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.stt: Optional[BaseSTT] = None
        self.llm_agent: Optional[BaseAgent] = None
        self.tts: Optional[BaseTTS] = None
        self.is_initialized = False

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        if not config.enable_logging:
            self.logger.setLevel(logging.CRITICAL)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Initialize all three pipeline components concurrently where possible."""
        try:
            self.logger.info("Initializing Audio Support Pipeline …")

            # STT
            self.logger.info("Initializing STT service …")
            self.stt = STTService(self.config.stt_config)
            await self.stt.initialize()
            self.logger.info("STT ready.")

            # LLM Agent
            self.logger.info("Initializing LLM agent …")
            self.llm_agent = CustomerSupportAgent(self.config.llm_config)
            await self.llm_agent.initialize()
            self.logger.info("LLM agent ready.")

            # TTS
            self.logger.info("Initializing TTS service …")
            self.tts = TTSService(self.config.tts_config)
            await self.tts.initialize()
            self.logger.info("TTS ready.")

            # Verify all components are up
            if not self.stt.is_ready():
                raise RuntimeError("STT failed to initialize.")
            if not self.llm_agent.is_initialized:
                raise RuntimeError("LLM agent failed to initialize.")
            if not self.tts.is_ready():
                raise RuntimeError("TTS failed to initialize.")

            self.is_initialized = True
            self.logger.info("Pipeline initialized successfully!")

        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {e}")
            await self.cleanup()
            raise

    async def cleanup(self) -> None:
        """Shutdown all components and release resources."""
        self.logger.info("Cleaning up pipeline resources …")
        try:
            if self.stt:
                await self.stt.cleanup()
            if self.llm_agent:
                await self.llm_agent.cleanup()
            if self.tts:
                await self.tts.cleanup()
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")
        finally:
            self.stt = None
            self.llm_agent = None
            self.tts = None
            self.is_initialized = False
            self.logger.info("Pipeline cleanup complete.")

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    async def process_audio_with_transcript(
        self, audio_bytes: bytes, **kwargs
    ) -> Tuple[bytes, TranscriptData, int]:
        """
        Full audio pipeline that also captures the conversation transcript
        and per-stage timings.

        Args:
            audio_bytes: Raw audio data (WAV / MP3 / FLAC / OGG).
            **kwargs: Extra options forwarded to each component.

        Returns:
            Tuple of:
                - response_audio (bytes): MP3-encoded synthesized reply.
                - transcript (TranscriptData): user_input + agent_response,
                  with per-stage latency in ``stage_timings``.
                - processing_time_ms (int): wall-clock time for the whole
                  STT → LLM → TTS round-trip.
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        total_start = time.perf_counter()
        stage_timings: Dict[str, int] = {}
        text_input: Optional[str] = None
        agent_response: Optional[str] = None

        # Step 1 – Speech to Text
        self.logger.info("Step 1/3 – Converting speech to text …")
        stt_start = time.perf_counter()
        try:
            text_input = await self.stt.transcribe(audio_bytes, **kwargs)
        except Exception as exc:
            stage_timings["stt_ms"] = int((time.perf_counter() - stt_start) * 1000)
            self.logger.error(f"STT stage failed: {exc}")
            raise PipelineStageError(
                stage="stt",
                message=f"STT failed: {exc}",
                user_input=None,
                agent_response=None,
                stage_timings=stage_timings,
                elapsed_ms=int((time.perf_counter() - total_start) * 1000),
                cause=exc,
            ) from exc
        stage_timings["stt_ms"] = int((time.perf_counter() - stt_start) * 1000)
        self.logger.info(f"Transcribed in {stage_timings['stt_ms']} ms: '{text_input}'")

        if not text_input.strip():
            self.logger.warning("Empty transcription received – substituting placeholder.")
            text_input = "Hello, can you help me?"

        # Step 2 – LLM Agent
        self.logger.info("Step 2/3 – Processing query with LLM agent …")
        llm_start = time.perf_counter()
        try:
            agent_response = await self.llm_agent.process_query(text_input, **kwargs)
        except Exception as exc:
            stage_timings["llm_ms"] = int((time.perf_counter() - llm_start) * 1000)
            self.logger.error(f"LLM stage failed: {exc}")
            raise PipelineStageError(
                stage="llm",
                message=f"LLM failed: {exc}",
                user_input=text_input,            # captured – partial recovery
                agent_response=None,
                stage_timings=stage_timings,
                elapsed_ms=int((time.perf_counter() - total_start) * 1000),
                cause=exc,
            ) from exc
        stage_timings["llm_ms"] = int((time.perf_counter() - llm_start) * 1000)
        self.logger.info(
            f"Agent replied in {stage_timings['llm_ms']} ms: '{agent_response[:120]}…'"
        )

        # Step 3 – Text to Speech
        self.logger.info("Step 3/3 – Synthesizing audio response …")
        tts_start = time.perf_counter()
        try:
            response_audio = await self.tts.synthesize(agent_response, **kwargs)
        except Exception as exc:
            stage_timings["tts_ms"] = int((time.perf_counter() - tts_start) * 1000)
            self.logger.error(f"TTS stage failed: {exc}")
            raise PipelineStageError(
                stage="tts",
                message=f"TTS failed: {exc}",
                user_input=text_input,            # captured – partial recovery
                agent_response=agent_response,    # captured – partial recovery
                stage_timings=stage_timings,
                elapsed_ms=int((time.perf_counter() - total_start) * 1000),
                cause=exc,
            ) from exc
        stage_timings["tts_ms"] = int((time.perf_counter() - tts_start) * 1000)
        self.logger.info(
            f"Audio synthesized in {stage_timings['tts_ms']} ms ({len(response_audio)} bytes)."
        )

        total_ms = int((time.perf_counter() - total_start) * 1000)
        transcript = self._create_transcript_data(
            user_input=text_input,
            agent_response=agent_response,
            stage_timings=stage_timings,
        )
        return response_audio, transcript, total_ms

    async def process_text_with_timing(
        self, text_input: str, **kwargs
    ) -> Tuple[str, bytes, int]:
        """
        Text-in pipeline (skips STT) with end-to-end timing.

        Args:
            text_input: Customer's text query.
            **kwargs: Extra options forwarded to LLM and TTS.

        Returns:
            Tuple of (agent_response_text, response_audio_bytes, processing_time_ms).
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        start = time.perf_counter()
        self.logger.info(f"Processing text query: '{text_input}'")

        agent_response = await self.llm_agent.process_query(text_input, **kwargs)
        self.logger.info(f"Agent response: '{agent_response[:120]}…'")

        response_audio = await self.tts.synthesize(agent_response, **kwargs)
        self.logger.info(f"Audio synthesized ({len(response_audio)} bytes).")

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return agent_response, response_audio, elapsed_ms

    @staticmethod
    def _create_transcript_data(
        user_input: str,
        agent_response: str,
        stage_timings: Optional[Dict[str, int]] = None,
    ) -> TranscriptData:
        """Bundle a user-input + agent-response pair into a TranscriptData."""
        return TranscriptData(
            user_input=user_input,
            agent_response=agent_response,
            stage_timings=stage_timings or {},
        )

    # ------------------------------------------------------------------
    # Legacy convenience wrappers (kept for backwards compatibility)
    # ------------------------------------------------------------------

    async def process_audio(self, audio_bytes: bytes, **kwargs) -> bytes:
        """Backwards-compatible wrapper – returns only the audio bytes."""
        audio, _transcript, _elapsed = await self.process_audio_with_transcript(
            audio_bytes, **kwargs
        )
        return audio

    async def process_text(self, text_input: str, **kwargs) -> Tuple[str, bytes]:
        """Backwards-compatible wrapper – returns (text, audio)."""
        text, audio, _elapsed = await self.process_text_with_timing(text_input, **kwargs)
        return text, audio

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    async def health_check(self) -> Dict[str, bool]:
        """Return the ready-state of every pipeline component."""
        return {
            "pipeline_initialized": self.is_initialized,
            "stt_ready": self.stt.is_ready() if self.stt else False,
            "llm_ready": self.llm_agent.is_initialized if self.llm_agent else False,
            "tts_ready": self.tts.is_ready() if self.tts else False,
        }


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

async def create_pipeline(
    stt_config: Dict[str, Any],
    llm_config: Dict[str, Any],
    tts_config: Dict[str, Any],
    enable_logging: bool = True,
) -> AudioSupportPipeline:
    """Create and initialize an AudioSupportPipeline in one call."""
    config = PipelineConfig(
        stt_config=stt_config,
        llm_config=llm_config,
        tts_config=tts_config,
        enable_logging=enable_logging,
    )
    pipeline = AudioSupportPipeline(config)
    await pipeline.initialize()
    return pipeline


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def main():
        stt_config = {"model": "base"}                      # Whisper base model
        llm_config = {"model": "gpt-3.5-turbo", "temperature": 0.7}
        tts_config = {"voice": "en-US-AriaNeural"}          # Edge TTS

        pipeline = await create_pipeline(stt_config, llm_config, tts_config)

        response_text, response_audio = await pipeline.process_text(
            "What is your return policy?"
        )
        print(f"Response: {response_text}")
        print(f"Audio bytes: {len(response_audio)}")

        await pipeline.cleanup()

    asyncio.run(main())
