"""
Shared pytest fixtures and helpers for the Audio Customer Support Agent test
suite.

Layout:
- ``unit`` tests use mocks and run fast (default selection).
- ``integration`` tests load real models / call real services. They are skipped
  by default unless ``RUN_INTEGRATION_TESTS=1`` is set or ``-m integration``
  is passed to pytest.
"""

from __future__ import annotations

import io
import os
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RUN_INTEGRATION = os.environ.get("RUN_INTEGRATION_TESTS") == "1"


@pytest.fixture(autouse=True)
def _isolate_llm_env(monkeypatch):
    """
    Force RAG-only mode in unit tests by removing any real OpenAI keys that
    might leak from a developer's shell or a loaded .env file. Integration
    tests that need a real key should set it explicitly.
    """
    for var in ("OPENAI_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def pytest_collection_modifyitems(config, items):
    """Skip ``@pytest.mark.integration`` tests unless explicitly enabled."""
    if RUN_INTEGRATION or any(
        m == "integration" for m in (config.getoption("-m") or "").split()
    ):
        return
    skipper = pytest.mark.skip(
        reason="integration test – set RUN_INTEGRATION_TESTS=1 or use `-m integration`"
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skipper)


def make_silent_wav_bytes(
    duration_seconds: float = 1.0,
    sample_rate: int = 16000,
    frequency: float = 0.0,
) -> bytes:
    """
    Generate a small in-memory WAV file.

    Defaults to a silent 1 s, 16 kHz mono clip. When ``frequency > 0`` it
    produces a sine wave at the given frequency – useful when a test wants
    audio that is not perfectly silent.
    """
    n_samples = int(duration_seconds * sample_rate)
    if frequency > 0:
        t = np.arange(n_samples) / sample_rate
        wave_data = (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    else:
        wave_data = np.zeros(n_samples, dtype=np.float32)

    int16 = (wave_data * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buffer.getvalue()


@pytest.fixture(scope="session")
def silent_wav_bytes() -> bytes:
    """One second of silence at 16 kHz mono, WAV-encoded."""
    return make_silent_wav_bytes()


@pytest.fixture(scope="session")
def tone_wav_bytes() -> bytes:
    """A 1 s 440 Hz sine wave – useful when silence is too edge-case-y."""
    return make_silent_wav_bytes(frequency=440.0)


@pytest.fixture(scope="session")
def chroma_db_path(tmp_path_factory) -> str:
    """
    Use an isolated ChromaDB directory for tests so we never touch the
    project's real ``data/chroma_db`` collection.
    """
    return str(tmp_path_factory.mktemp("chroma_db_test"))


@pytest.fixture
def patch_chroma_path(monkeypatch, chroma_db_path: str):
    """
    Redirect ``CustomerSupportAgent._setup_knowledge_base`` to use a temporary
    ChromaDB directory. Done by monkey-patching ``chromadb.PersistentClient``.
    """

    import chromadb

    real_persistent_client = chromadb.PersistentClient

    def _redirected(path: Optional[str] = None, *args, **kwargs):  # noqa: D401
        return real_persistent_client(path=chroma_db_path, *args, **kwargs)

    monkeypatch.setattr(chromadb, "PersistentClient", _redirected)
    yield chroma_db_path
