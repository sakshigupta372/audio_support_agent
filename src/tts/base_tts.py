"""
Text-to-Speech (TTS) Service

Implements synthesis using Microsoft Edge TTS via the `edge-tts` library.
No API key or account needed – it streams audio from Microsoft's free
Edge browser TTS service.

Install: pip install edge-tts

Popular voices:
  en-US-AriaNeural    – natural female voice (default)
  en-US-GuyNeural     – natural male voice
  en-GB-SoniaNeural   – British female voice
  en-AU-NatashaNeural – Australian female voice

Full list: run `edge-tts --list-voices` in a terminal.
"""

import io
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


class BaseTTS(ABC):
    """Abstract base class for Text-to-Speech implementations."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the TTS service."""
        pass

    @abstractmethod
    async def synthesize(self, text: str, **kwargs) -> bytes:
        """Convert text to audio bytes."""
        pass

    @abstractmethod
    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        """Convert text to audio and return a seekable BytesIO buffer."""
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources."""
        pass

    def is_ready(self) -> bool:
        """Return True if the service is ready to synthesize."""
        return self.is_initialized


class TTSService(BaseTTS):
    """
    TTS implementation using Microsoft Edge TTS (free, no API key).

    Produces high-quality MP3 audio using the same neural voices
    available in the Microsoft Edge browser.

    Install: pip install edge-tts
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.client = None   # set to "edge_tts" sentinel after init
        self.voice = None
        self.model = None    # unused for Edge TTS; kept for interface parity

    async def initialize(self) -> None:
        """Verify that edge-tts is importable and store the configured voice."""
        try:
            import edge_tts  # noqa: F401 – just confirm it's installed

            self.voice = self.config.get("voice", "en-US-AriaNeural")
            self.client = "edge_tts"
            self.is_initialized = True
            logger.info(f"TTSService initialized with voice '{self.voice}'.")

        except ImportError:
            raise ImportError(
                "edge-tts is not installed. "
                "Run: pip install edge-tts"
            )
        except Exception as e:
            logger.error(f"TTS initialization failed: {e}")
            raise

    async def synthesize(self, text: str, **kwargs) -> bytes:
        """
        Synthesize speech from text and return raw MP3 bytes.

        Args:
            text: The text to convert to speech.
            **kwargs:
                voice (str): Override the configured voice for this call.

        Returns:
            bytes: MP3-encoded audio data.
        """
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized. Call initialize() first.")

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        import edge_tts

        voice = kwargs.get("voice", self.voice)

        try:
            communicate = edge_tts.Communicate(text, voice)
            audio_bytes = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_bytes += chunk["data"]

            if not audio_bytes:
                raise RuntimeError("Edge TTS returned empty audio. Check network connectivity.")

            logger.info(f"Synthesized {len(audio_bytes)} bytes for text: '{text[:60]}…'")
            return audio_bytes

        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            raise

    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        """
        Synthesize speech and return the result as a seekable BytesIO buffer.

        Useful for streaming scenarios or when a file-like object is needed.
        """
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized. Call initialize() first.")

        audio_bytes = await self.synthesize(text, **kwargs)
        buffer = io.BytesIO(audio_bytes)
        buffer.seek(0)
        return buffer

    async def cleanup(self) -> None:
        """Release TTS resources."""
        self.client = None
        self.is_initialized = False
        logger.info("TTSService cleaned up.")

    async def get_available_voices(self) -> List[Dict[str, Any]]:
        """
        Return a list of available Edge TTS voices.

        Each entry contains at minimum 'Name' and 'ShortName'.
        """
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized. Call initialize() first.")

        try:
            import edge_tts

            voices_manager = await edge_tts.list_voices()
            return [
                {
                    "voice_id": v["ShortName"],
                    "name": v["FriendlyName"],
                    "locale": v.get("Locale", ""),
                    "gender": v.get("Gender", ""),
                }
                for v in voices_manager
            ]
        except Exception as e:
            logger.error(f"Failed to list voices: {e}")
            return []
