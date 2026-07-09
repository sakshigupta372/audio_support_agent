"""
Speech-to-Text (STT) Service

Implements transcription using OpenAI Whisper (local inference, no API key needed).
Falls back gracefully when the model is unavailable.

Supported Whisper model sizes: tiny, base, small, medium, large
- tiny   ~39M params  – fastest, lowest accuracy
- base   ~74M params  – good balance for most use-cases  (default)
- small  ~244M params – better accuracy, still fast
- medium ~769M params – high accuracy
- large  ~1550M params – best accuracy, slowest

Audio decoding strategy (Windows-friendly, no system ffmpeg required):
1. Decode WAV / FLAC / OGG in-process via `soundfile` (libsndfile) and pass
   a numpy array directly to Whisper – this avoids shelling out to ffmpeg.
2. For other formats (MP3, M4A, WebM, …), fall back to Whisper's own
   ffmpeg subprocess pathway, but seed PATH with the binary bundled by
   `imageio-ffmpeg` so it works on machines without a system ffmpeg.
"""

import os
import logging
import tempfile
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


def _ensure_ffmpeg_on_path() -> None:
    """
    Make sure an ffmpeg binary is reachable from PATH.

    Whisper falls back to a `subprocess.run(["ffmpeg", ...])` call for any
    container format other than WAV/FLAC/OGG. On Windows the binary is rarely
    pre-installed, so we transparently use the one bundled with the
    `imageio-ffmpeg` wheel.
    """
    try:
        import shutil
        if shutil.which("ffmpeg"):
            return  # already available
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_dir = os.path.dirname(ffmpeg_exe)
        if ffmpeg_dir and ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
            logger.info(f"Added bundled ffmpeg to PATH: {ffmpeg_dir}")
    except Exception as e:
        # Non-fatal: WAV/FLAC/OGG will still work via soundfile.
        logger.debug(f"Could not register bundled ffmpeg: {e}")


class BaseSTT(ABC):
    """Abstract base class for Speech-to-Text implementations."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the STT service."""
        pass

    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """Transcribe audio bytes to text."""
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources."""
        pass

    def is_ready(self) -> bool:
        """Return True if the service is ready to transcribe."""
        return self.is_initialized


class STTService(BaseSTT):
    """
    STT implementation using OpenAI Whisper (local inference).

    No API key required. The model is downloaded once and cached locally
    by the `openai-whisper` library (~74 MB for the 'base' model).

    Install: pip install openai-whisper
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.client = None          # whisper.Model instance
        self._model_name = None
        self._lazy_load = bool(self.config.get("lazy_load", False))

    def _load_model(self) -> None:
        """Load Whisper model into memory (called eagerly or lazily)."""
        _ensure_ffmpeg_on_path()
        import whisper

        self._model_name = self.config.get("model", "base")
        logger.info(f"Loading Whisper model '{self._model_name}' …")
        self.client = whisper.load_model(self._model_name)
        logger.info(f"Whisper model '{self._model_name}' loaded successfully.")

    async def initialize(self) -> None:
        """
        Initialize STT.

        If `lazy_load` is true, defer model allocation until first audio
        transcription. This is useful for very low-memory deployments.
        """
        try:
            if self._lazy_load:
                self._model_name = self.config.get("model", "base")
                logger.info(
                    f"STT lazy-load enabled; Whisper '{self._model_name}' "
                    "will load on first transcription request."
                )
                _ensure_ffmpeg_on_path()
            else:
                self._load_model()
            self.is_initialized = True

        except ImportError:
            raise ImportError(
                "openai-whisper is not installed. "
                "Run: pip install openai-whisper"
            )
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    @staticmethod
    def _decode_audio_in_process(audio_bytes: bytes):
        """
        Try to decode `audio_bytes` to a mono 16 kHz float32 numpy array
        using `soundfile` (libsndfile). Returns the array or `None` if the
        format isn't supported by libsndfile (e.g. MP3 / M4A / WebM).
        """
        try:
            import io
            import numpy as np
            import soundfile as sf

            data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

            # Down-mix to mono
            if data.ndim == 2:
                data = data.mean(axis=1)

            # Resample to Whisper's expected 16 kHz if needed
            if sample_rate != 16000:
                # Lightweight linear interpolation – good enough for STT and
                # avoids dragging in scipy/librosa.
                target_len = int(round(len(data) * 16000 / sample_rate))
                if target_len > 0:
                    x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                    data = np.interp(x_new, x_old, data).astype(np.float32)

            return data
        except Exception as e:
            logger.debug(f"In-process audio decode failed ({e}); falling back to ffmpeg.")
            return None

    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """
        Transcribe raw audio bytes to text using Whisper.

        Whisper expects a file path, so the bytes are written to a
        temporary WAV file and deleted after transcription.

        Args:
            audio_bytes: Raw audio data (WAV recommended; 16 kHz mono works best).
            **kwargs:
                language (str): Force a specific language, e.g. "en". Defaults to
                                auto-detection.

        Returns:
            str: The transcribed text (stripped of leading/trailing whitespace).
        """
        if not self.is_ready():
            raise RuntimeError("STT service not initialized. Call initialize() first.")

        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty.")

        # Lazy-load mode: allocate Whisper only when audio endpoint is used.
        if self.client is None:
            self._load_model()

        language = kwargs.get("language", None)
        transcribe_options: Dict[str, Any] = {}
        if language:
            transcribe_options["language"] = language

        # Fast path – decode in-process (no ffmpeg subprocess needed).
        audio_array = self._decode_audio_in_process(audio_bytes)
        if audio_array is not None:
            try:
                result = self.client.transcribe(audio_array, **transcribe_options)
                text = result.get("text", "").strip()
                logger.info(
                    f"Transcription complete (in-process decode): "
                    f"'{text[:80]}{'…' if len(text) > 80 else ''}'"
                )
                return text
            except Exception as e:
                logger.warning(f"In-process transcription failed ({e}); retrying via temp file.")

        # Fallback – write to disk and let Whisper invoke ffmpeg.
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            result = self.client.transcribe(tmp_path, **transcribe_options)
            text = result.get("text", "").strip()
            logger.info(f"Transcription complete: '{text[:80]}{'…' if len(text) > 80 else ''}'")
            return text

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    async def cleanup(self) -> None:
        """Release the Whisper model from memory."""
        self.client = None
        self.is_initialized = False
        logger.info("STTService cleaned up.")
