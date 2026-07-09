"""
Streamlit UI for Audio Customer Support Agent Testing

This application provides a comprehensive interface to test all the endpoints
of the Audio Customer Support Agent API server.

Features:
- Text-based chat with the agent
- Audio recording and playback
- File upload for audio testing
- Health monitoring
- Debug endpoints for individual components
- Real-time API status checking

Run with: streamlit run streamlit_app.py
"""

import base64
import io
import json
import re
import time
import wave
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import streamlit as st

# Audio recording imports
try:
    import sounddevice as sd
    AUDIO_RECORDING_AVAILABLE = True
except (ImportError, OSError):
    AUDIO_RECORDING_AVAILABLE = False
    st.warning(
        "Audio recording not available in this environment (missing PortAudio). "
        "Upload an audio file instead."
    )

# Configuration
DEFAULT_SERVER_URL = "http://localhost:8000"
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

def init_session_state():
    """Initialize Streamlit session state variables."""
    if "server_url" not in st.session_state:
        st.session_state.server_url = DEFAULT_SERVER_URL
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "server_status" not in st.session_state:
        st.session_state.server_status = "Unknown"
    if "recording" not in st.session_state:
        st.session_state.recording = False
    if "audio_data" not in st.session_state:
        st.session_state.audio_data = None
    if "last_audio_result" not in st.session_state:
        st.session_state.last_audio_result = None

def check_server_status(server_url: str) -> Dict[str, Any]:
    """Check if the API server is running and get health status."""
    try:
        # Check root endpoint
        response = requests.get(f"{server_url}/", timeout=5)
        if response.status_code == 200:
            root_info = response.json()
        else:
            root_info = {"status": "error"}
        
        # Check health endpoint
        health_response = requests.get(f"{server_url}/health", timeout=5)
        if health_response.status_code == 200:
            health_info = health_response.json()
        else:
            health_info = {"status": "unhealthy", "message": "Health endpoint failed"}
        
        return {
            "server_running": True,
            "root_info": root_info,
            "health_info": health_info
        }
    except requests.exceptions.RequestException as e:
        return {
            "server_running": False,
            "error": str(e)
        }

def send_text_message(server_url: str, text: str, parameters: Dict[str, Any] = None) -> Dict[str, Any]:
    """Send text message to the chat endpoint."""
    try:
        payload = {
            "text": text,
            "parameters": parameters or {}
        }
        
        response = requests.post(
            f"{server_url}/chat/text",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        if response.status_code == 200:
            return {
                "success": True,
                "data": response.json()
            }
        else:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}: {response.text}"
            }
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "error": str(e)
        }

def send_audio_message(server_url: str, audio_data: bytes) -> Dict[str, Any]:
    """
    Send audio to ``/chat/audio`` and parse the JSON response.

    The endpoint always returns JSON. On success::

        {"success": true, "audio_response": "<b64>",
         "transcript": {"user_input": ..., "agent_response": ...},
         "processing_time_ms": 2050,
         "processing_metadata": {"stt_ms": ..., "llm_ms": ..., "tts_ms": ...}}

    On a pipeline failure (per ``mid_session_requirements/example_responses.json``)::

        {"success": false, "error": "STT service temporarily unavailable",
         "transcript": {"user_input": null, "agent_response": null},
         "processing_time_ms": 100}
    """
    try:
        files = {'audio': ('audio.wav', audio_data, 'audio/wav')}
        response = requests.post(
            f"{server_url}/chat/audio",
            files=files,
            timeout=60,
        )

        # Operational HTTP errors (503 / 400) – no JSON body to parse.
        if response.status_code in (400, 503):
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            return {"success": False, "error": f"HTTP {response.status_code}: {detail}"}

        try:
            body = response.json()
        except ValueError as e:
            return {"success": False, "error": f"Server returned non-JSON response: {e}"}

        if not body.get("success", False):
            return {
                "success": False,
                "error": body.get("error", "Unknown pipeline error"),
                "transcript": body.get("transcript") or {},
                "processing_time_ms": body.get("processing_time_ms", 0),
            }

        b64_audio = body.get("audio_response", "")
        try:
            audio_bytes = base64.b64decode(b64_audio) if b64_audio else b""
        except (ValueError, TypeError) as decode_err:
            return {"success": False, "error": f"Failed to decode audio: {decode_err}"}

        return {
            "success": True,
            "audio_data": audio_bytes,
            "content_type": "audio/mpeg",
            "transcript": body.get("transcript", {}),
            "processing_time_ms": body.get("processing_time_ms", 0),
            "processing_metadata": body.get("processing_metadata") or {},
        }
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": str(e)}


def record_audio(sample_rate: int = AUDIO_SAMPLE_RATE) -> Optional[bytes]:
    """Record audio using sounddevice with user control."""
    if not AUDIO_RECORDING_AVAILABLE:
        st.error("Audio recording not available. Please install sounddevice.")
        return None
    
    try:
        # Simple 10-second recording - user can stop early by clicking stop
        duration = 10  # Maximum duration
        st.info(" Recording will last up to 10 seconds. Speak now!")
        
        # Record audio
        audio_data = sd.rec(int(duration * sample_rate), 
                           samplerate=sample_rate, 
                           channels=AUDIO_CHANNELS,
                           dtype=np.float32)
        sd.wait()  # Wait until recording is finished
        
        # Convert to WAV bytes
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        # Create WAV file in memory
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(AUDIO_CHANNELS)
            wav_file.setsampwidth(2)  # 2 bytes for int16
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_int16.tobytes())
        
        return wav_buffer.getvalue()
    
    except Exception as e:
        st.error(f"Error recording audio: {str(e)}")
        return None

# ---------------------------------------------------------------------------
# Agent-response parsing & rendering
# ---------------------------------------------------------------------------

# Matches the "Based on our knowledge base[ (reason)]:" header that the agent
# uses for both pure RAG-only and LLM-fallback paths.
_RAG_HEADER_RE = re.compile(
    r"^\s*Based on our knowledge base(?:\s*\(([^)]+)\))?\s*:\s*",
    re.IGNORECASE,
)

# Matches "**Title** (Category: shipping)\n<body>" repeating with optional
# "---" separators in between.
_RAG_DOC_RE = re.compile(
    r"\*\*(?P<title>[^*]+?)\*\*\s*\(Category:\s*(?P<category>[^)]+)\)\s*\n"
    r"(?P<body>.*?)(?=\n\s*---\s*\n\s*\*\*|\Z)",
    re.DOTALL,
)

# Tailwind-ish category pill colors.
_CATEGORY_COLORS = {
    "returns":   ("#fee2e2", "#991b1b"),
    "shipping":  ("#dbeafe", "#1e40af"),
    "support":   ("#dcfce7", "#166534"),
    "warranty":  ("#fef3c7", "#92400e"),
    "technical": ("#ede9fe", "#5b21b6"),
    "account":   ("#e0e7ff", "#3730a3"),
    "orders":    ("#fce7f3", "#9d174d"),
    "payment":   ("#cffafe", "#155e75"),
    "billing":   ("#fef9c3", "#854d0e"),
    "products":  ("#f3e8ff", "#6b21a8"),
}


def parse_agent_response(text: str) -> Dict[str, Any]:
    """
    Parse an agent reply into a structured form.

    Returns a dict with:
      - mode: 'rag' (recognized RAG envelope) or 'natural' (free-form LLM reply)
      - fallback_reason: optional string from the "(...)" parenthetical
      - documents: list of {title, category, content}
      - raw: the original text
    """
    if not text:
        return {"mode": "natural", "fallback_reason": None, "documents": [], "raw": ""}

    header = _RAG_HEADER_RE.match(text)
    if not header:
        return {"mode": "natural", "fallback_reason": None, "documents": [], "raw": text}

    body = text[header.end():]
    docs: List[Dict[str, str]] = []
    for m in _RAG_DOC_RE.finditer(body):
        docs.append({
            "title": m.group("title").strip(),
            "category": m.group("category").strip(),
            "content": m.group("body").strip().rstrip("-").strip(),
        })

    return {
        "mode": "rag",
        "fallback_reason": header.group(1),
        "documents": docs,
        "raw": text,
    }


def _category_pill(category: str) -> str:
    bg, fg = _CATEGORY_COLORS.get(category.lower(), ("#e5e7eb", "#374151"))
    return (
        f"<span style='display:inline-block;padding:2px 10px;border-radius:999px;"
        f"background:{bg};color:{fg};font-size:0.75rem;font-weight:600;"
        f"text-transform:uppercase;letter-spacing:0.04em'>{category}</span>"
    )


def render_agent_response(parsed: Dict[str, Any], processing_time_ms: Optional[int] = None) -> None:
    """Render a parsed agent reply as Streamlit components."""
    if parsed["mode"] == "natural":
        st.markdown(parsed["raw"] or "_(empty response)_")
        if processing_time_ms is not None:
            st.caption(f"Processing time: {processing_time_ms} ms")
        return

    if parsed["fallback_reason"]:
        st.warning(
            f"**Knowledge-base mode** — {parsed['fallback_reason']}. "
            "The natural-language ReAct agent was bypassed."
        )
    else:
        st.caption("Knowledge-base results")

    if not parsed["documents"]:
        st.markdown(parsed["raw"])
    else:
        for i, doc in enumerate(parsed["documents"], start=1):
            with st.container(border=True):
                cols = st.columns([6, 2])
                cols[0].markdown(f"**{i}. {doc['title']}**")
                cols[1].markdown(_category_pill(doc["category"]), unsafe_allow_html=True)
                st.markdown(doc["content"])

    if processing_time_ms is not None:
        st.caption(f"Retrieved {len(parsed['documents'])} documents · {processing_time_ms} ms")


def create_audio_player(audio_data: bytes, label: str = "Audio Response"):
    """Create an audio player widget for audio data."""
    if audio_data:
        st.audio(audio_data, format='audio/mpeg')
        
        # Provide download button
        st.download_button(
            label=f"Download {label}",
            data=audio_data,
            file_name=f"{label.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3",
            mime="audio/mpeg"
        )


# ---------------------------------------------------------------------------
# Bonus: waveform visualization
# ---------------------------------------------------------------------------

def _decode_audio_for_plot(audio_bytes: bytes) -> Optional[Dict[str, Any]]:
    """
    Decode arbitrary audio bytes into a downsampled mono float array suitable
    for ``st.line_chart``.

    Tries ``soundfile`` first (handles WAV/FLAC/OGG natively).  If that fails
    (e.g. for MP3 / M4A on a machine without libsndfile codecs), falls back
    to ``imageio_ffmpeg`` to decode via ffmpeg.

    Returns ``{"samples": np.ndarray, "sample_rate": int, "duration_s": float}``
    or ``None`` if no decoder could parse the bytes.
    """
    if not audio_bytes:
        return None

    # Fast path – soundfile (libsndfile) for WAV/FLAC/OGG.
    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)
        return {
            "samples": data.astype(np.float32),
            "sample_rate": int(sr),
            "duration_s": float(len(data) / sr) if sr else 0.0,
        }
    except Exception:
        pass

    # Fallback – pipe bytes through ffmpeg → s16le PCM @ 16 kHz mono.
    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-loglevel", "quiet", "-i", "pipe:0",
             "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=audio_bytes,
            capture_output=True,
            check=True,
        )
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return {"samples": pcm, "sample_rate": 16000, "duration_s": len(pcm) / 16000.0}
    except Exception:
        return None


def render_waveform(audio_bytes: bytes, label: str = "Waveform") -> None:
    """
    Render a waveform visualization for the given audio bytes.

    Bonus: "Audio Visualization – Add waveform display for recorded audio."
    Uses ``st.line_chart`` so we don't pull in matplotlib.
    """
    decoded = _decode_audio_for_plot(audio_bytes)
    if decoded is None:
        st.caption("_(waveform unavailable – format not decodable)_")
        return

    samples = decoded["samples"]
    if samples.size == 0:
        st.caption("_(waveform unavailable – empty audio)_")
        return

    # Down-sample to a reasonable number of points so the chart stays snappy.
    target_points = 800
    if samples.size > target_points:
        step = samples.size // target_points
        samples = samples[: step * target_points].reshape(target_points, step).mean(axis=1)

    st.caption(
        f"{label} · {decoded['duration_s']:.2f}s · {decoded['sample_rate']} Hz "
        f"· peak {float(np.abs(samples).max()):.2f}"
    )
    st.line_chart(samples, height=120, width="stretch")


# ---------------------------------------------------------------------------
# Bonus: real-time per-stage progress + post-hoc step-by-step display
# ---------------------------------------------------------------------------

def render_stage_steps(meta: Dict[str, Any], total_ms: int) -> None:
    """
    Render a step-by-step breakdown of the STT → LLM → TTS pipeline.

    Bonus: "Real-time Processing – Show progress indicators during processing".
    Since ``/chat/audio`` is a single synchronous call we can't stream true
    per-stage events back, but we do receive per-stage timings in the
    response and surface them as a tidy completed-step display.
    """
    steps = [
        ("Speech-to-Text", meta.get("stt_ms")),
        ("LLM + RAG",       meta.get("llm_ms")),
        ("Text-to-Speech",  meta.get("tts_ms")),
    ]
    for name, ms in steps:
        if ms is None:
            st.markdown(f"- **{name}** — _skipped or failed_")
        else:
            st.markdown(f"- **{name}** — {ms} ms ({ms / max(total_ms, 1) * 100:.0f}%)")

def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Audio Support Agent Tester",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    init_session_state()
    
    # Main title
    st.title(" Audio Customer Support Agent Tester")
    st.markdown("### Test all endpoints of your Audio Support Agent implementation")
    
    # Sidebar configuration
    with st.sidebar:
        st.header(" Configuration")
        
        # Server URL configuration
        server_url = st.text_input(
            "API Server URL",
            value=st.session_state.server_url,
            help="URL of your FastAPI server"
        )
        st.session_state.server_url = server_url
        
        # Server status check
        if st.button("🔄 Check Server Status"):
            with st.spinner("Checking server..."):
                status = check_server_status(server_url)
                st.session_state.server_status = status
        
        # Display server status
        if st.session_state.server_status != "Unknown":
            status = st.session_state.server_status
            if isinstance(status, dict) and status.get("server_running"):
                st.success(" Server is running")
                health = status.get("health_info", {})
                if health.get("status") == "healthy":
                    st.success(" All components ready")
                elif health.get("status") == "unhealthy":
                    st.warning(f" {health.get('message', 'Some components not ready')}")
                else:
                    st.info(" Health status unknown")
            else:
                st.error(" Server not accessible")
                if status.get("error"):
                    st.error(f"Error: {status['error']}")
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        " Text Chat", 
        " Audio Chat", 
        " Health Monitor",
        " Documentation"
    ])
    
    with tab1:
        st.header(" Text Chat Interface")
        st.markdown("Test the text-based conversation with your customer support agent.")
        
        # Chat interface
        user_message = st.text_input(
            "Your message:",
            placeholder="Ask about returns, shipping, support, etc.",
            key="text_input"
        )
        
        send_text = st.button("Send Message", type="primary", key="send_text_btn")
        
        # Send message
        if send_text and user_message:
            # Send request
            with st.spinner("Sending message..."):
                result = send_text_message(server_url, user_message)
            
            # Add to chat history
            timestamp = datetime.now().strftime("%H:%M:%S")
            st.session_state.chat_history.append({
                "timestamp": timestamp,
                "user": user_message,
                "result": result
            })
        
        # Display chat history
        if st.session_state.chat_history:
            st.subheader("Conversation History")

            for i, chat in enumerate(reversed(st.session_state.chat_history[-10:])):
                with st.container():
                    # ----- User message ------------------------------------
                    st.markdown(f"**You** · `{chat['timestamp']}`")
                    with st.container(border=True):
                        st.markdown(chat['user'])

                    # ----- Agent reply -------------------------------------
                    if chat['result']['success']:
                        response_data = chat['result']['data']
                        response_text = response_data.get('response_text', '')
                        elapsed = response_data.get('processing_time_ms', 0)

                        parsed = parse_agent_response(response_text)
                        mode_label = (
                            "Natural-language reply"
                            if parsed["mode"] == "natural"
                            else f"RAG retrieval ({len(parsed['documents'])} docs)"
                        )
                        st.markdown(
                            f"**Agent** · `{elapsed/1000:.2f}s` · _{mode_label}_"
                        )
                        render_agent_response(parsed, processing_time_ms=elapsed)
                        if response_data.get('audio_available'):
                            st.caption("Audio version is available via the Audio Chat tab.")
                    else:
                        st.error(f"Error: {chat['result'].get('error', 'unknown error')}")

                    st.divider()
        
        # Clear chat history
        if st.button(" Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    with tab2:
        st.header("Enhanced Audio Chat")
        st.markdown(
            "Record or upload audio, then receive an audio reply **with a transcript** "
            "and per-stage processing times."
        )

        col_left, col_right = st.columns([1, 1], gap="large")

        # ----- Left column: Audio controls (input + playback) ----------------
        with col_left:
            st.subheader("Audio Controls")

            if AUDIO_RECORDING_AVAILABLE:
                if st.button("Record Audio (10s)", key="start_recording", type="primary"):
                    with st.spinner("Recording for 10 seconds… Speak now!"):
                        st.session_state.audio_data = record_audio()
                    if st.session_state.audio_data:
                        st.success("Recording completed.")
            else:
                st.warning("Audio recording not available. Install sounddevice to record.")

            if st.session_state.audio_data:
                st.markdown("**Your audio:**")
                st.audio(st.session_state.audio_data, format="audio/wav")
                # Bonus: waveform visualization of the input audio.
                render_waveform(st.session_state.audio_data, label="Input waveform")

            st.markdown("**Or upload an audio file:**")
            uploaded_file = st.file_uploader(
                "Choose audio file",
                type=["wav", "mp3", "ogg", "flac", "m4a"],
                help="Bonus: Multi-format support — WAV, MP3, OGG, FLAC, or M4A.",
            )
            if uploaded_file:
                st.session_state.audio_data = uploaded_file.read()
                st.audio(st.session_state.audio_data)
                render_waveform(st.session_state.audio_data, label="Uploaded waveform")

            send_clicked = st.button(
                "Send Audio to Agent",
                type="primary",
                disabled=not st.session_state.audio_data,
                key="send_audio_btn",
            )

            if send_clicked and st.session_state.audio_data:
                # Bonus: real-time progress indicator using st.status.  We
                # can't stream per-stage events from a single sync call, but
                # we *can* show the user that work is in flight and then
                # mark each stage complete when timings arrive.
                with st.status("Processing audio…", expanded=True) as status:
                    st.write("📤 Uploading audio to API server")
                    st.write("🎙️ Transcribing speech (Whisper)…")
                    st.write("🧠 Querying LLM agent (RAG + GPT)…")
                    st.write("🔊 Synthesizing reply (Edge TTS)…")
                    st.session_state.last_audio_result = send_audio_message(
                        server_url, st.session_state.audio_data
                    )
                    res = st.session_state.last_audio_result
                    if res and res.get("success"):
                        meta = res.get("processing_metadata") or {}
                        total = res.get("processing_time_ms", 0)
                        status.update(
                            label=f"Done in {total / 1000:.2f}s "
                                  f"(STT {meta.get('stt_ms', 0)}ms · "
                                  f"LLM {meta.get('llm_ms', 0)}ms · "
                                  f"TTS {meta.get('tts_ms', 0)}ms)",
                            state="complete",
                        )
                    else:
                        status.update(
                            label=f"Failed: {res.get('error', 'unknown error')}",
                            state="error",
                        )

            last = st.session_state.get("last_audio_result")
            if last and last.get("success") and last.get("audio_data"):
                st.markdown("**Agent reply (audio):**")
                create_audio_player(last["audio_data"], "Agent Response")
                render_waveform(last["audio_data"], label="Reply waveform")
            elif last and not last.get("success"):
                st.error(f"Error: {last.get('error')}")

        # ----- Right column: Transcript display ------------------------------
        with col_right:
            st.subheader("Transcript")

            last = st.session_state.get("last_audio_result")
            if not last:
                st.info("Send audio to see the transcript here.")
            elif not last.get("success"):
                # Structured error: surface the friendly reason from the
                # server's ErrorAudioResponse, plus a *partial* transcript if
                # the pipeline managed to capture anything before failing
                # (bonus: graceful error recovery).
                st.error(f"Pipeline error: {last.get('error', 'Unknown error')}")
                tx = last.get("transcript") or {}
                user_input = tx.get("user_input")
                agent_response = tx.get("agent_response")
                with st.container(border=True):
                    st.markdown("**You said:**")
                    if user_input:
                        st.success("Recovered from STT before failure")
                        st.markdown(f"> {user_input}")
                    else:
                        st.markdown("> _not captured_")
                with st.container(border=True):
                    st.markdown("**Agent response:**")
                    if agent_response:
                        st.success("Recovered from LLM before failure")
                        st.markdown(agent_response)
                    else:
                        st.markdown("_not generated_")
            else:
                tx = last.get("transcript") or {}
                user_input = tx.get("user_input", "")
                agent_response = tx.get("agent_response", "")

                with st.container(border=True):
                    st.markdown("**You said:**")
                    st.markdown(f"> {user_input or '_(no transcription)_'}")

                with st.container(border=True):
                    st.markdown("**Agent response:**")
                    st.markdown(agent_response or "_(no response)_")

        # ----- Bottom: Processing time + per-stage metadata ------------------
        last = st.session_state.get("last_audio_result")
        if last:
            st.divider()
            st.subheader("Processing Time")

            total_ms = last.get("processing_time_ms", 0)
            meta = last.get("processing_metadata") or {}

            cols = st.columns(4)
            cols[0].metric("Total", f"{total_ms / 1000:.2f} s")
            cols[1].metric("STT", f"{(meta.get('stt_ms') or 0)} ms")
            cols[2].metric("LLM", f"{(meta.get('llm_ms') or 0)} ms")
            cols[3].metric("TTS", f"{(meta.get('tts_ms') or 0)} ms")

            # Bonus: per-stage step-by-step breakdown.
            with st.expander("Stage-by-stage breakdown", expanded=False):
                render_stage_steps(meta, total_ms)
    
    with tab3:
        st.header(" Health Monitor")
        st.markdown("Monitor the health and status of all pipeline components.")
        
        # Auto-refresh option
        auto_refresh = st.checkbox("🔄 Auto-refresh every 10 seconds")
        
        # Manual refresh
        if st.button("🔄 Refresh Status") or auto_refresh:
            with st.spinner("Checking component health..."):
                status = check_server_status(server_url)
                st.session_state.server_status = status
        
        # Display detailed status
        if st.session_state.server_status != "Unknown":
            status = st.session_state.server_status
            
            if isinstance(status, dict) and status.get("server_running"):
                # Server info
                st.subheader(" Server Information")
                root_info = status.get("root_info", {})
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Server Status", " Running")
                with col2:
                    st.metric("API Version", root_info.get("version", "Unknown"))
                with col3:
                    st.metric("Last Check", datetime.now().strftime("%H:%M:%S"))
                
                # Component health
                st.subheader(" Component Health")
                health_info = status.get("health_info", {})
                components = health_info.get("components", {})
                
                col1, col2 = st.columns(2)
                with col1:
                    for component, is_healthy in components.items():
                        icon = "" if is_healthy else ""
                        st.metric(f"{component}", f"{icon} {'Ready' if is_healthy else 'Not Ready'}")
                
                with col2:
                    overall_status = health_info.get("status", "unknown")
                    status_icon = "" if overall_status == "healthy" else "" if overall_status == "unhealthy" else ""
                    st.metric("Overall Status", f"{status_icon} {overall_status.title()}")
                    
                    if health_info.get("message"):
                        st.info(health_info["message"])
            else:
                st.error(" Server not accessible")
                if status.get("error"):
                    st.error(f"Connection error: {status['error']}")
                
                st.markdown("""
                **Troubleshooting:**
                1. Make sure your FastAPI server is running
                2. Check the server URL is correct
                3. Verify the server is accessible from this machine
                4. Check for any firewall or network issues
                """)
        
        # Auto-refresh logic
        if auto_refresh:
            time.sleep(1)  # Small delay to prevent too frequent updates
            st.rerun()
    
    with tab4:
        st.header(" Documentation & Help")
        st.markdown("Quick reference for using the Audio Support Agent Tester.")
        
        st.subheader(" Getting Started")
        st.markdown("""
        1. **Start your API server:**
           ```bash
           cd audio_support_agent
           python -m src.api.server
           ```
        
        2. **Check server status** in the sidebar
        
        3. **Try text chat** to test the LLM agent
        
        4. **Test audio processing** with the Audio Chat tab
        """)
        
        st.subheader(" API Endpoints Available")
        endpoints = {
            "GET /": "Root endpoint with API information",
            "GET /health": "Health check for all components",
            "POST /chat/text": "Text-based conversation with the agent",
            "POST /chat/audio": "Complete audio pipeline (STT → LLM → TTS)",
        }
        
        for endpoint, description in endpoints.items():
            st.markdown(f"- **`{endpoint}`**: {description}")
        
        st.subheader(" Audio Requirements")
        st.markdown("""
        **For audio recording:**
        - Install sounddevice: `pip install sounddevice`
        - Microphone access required
        - Supported formats: WAV (recommended), MP3, OGG, FLAC, M4A

        **For best results:**
        - Use quiet environment
        - Speak clearly into microphone
        - Keep recordings between 2-10 seconds
        - Test with different audio files

        **Bonus features in this UI:**
        - Multi-format upload (WAV, MP3, OGG, FLAC, M4A)
        - Live progress indicator during STT → LLM → TTS
        - Waveform visualization for input + reply audio
        - Graceful error recovery — partial transcript surfaced when a
          downstream stage (LLM / TTS) fails after STT succeeded
        """)
        
        st.subheader(" Troubleshooting")
        st.markdown("""
        **Common issues:**
        
        - **Server not responding**: Check if FastAPI server is running on correct port
        - **Audio recording fails**: Install sounddevice and check microphone permissions
        - **STT errors**: Verify your STT implementation and API keys
        - **TTS errors**: Check TTS service configuration and API keys
        - **LLM errors**: Ensure LLM service is properly configured
        
        **Tips:**
        - Check the Health Monitor tab for component status
        - Use Debug Tools to test components individually
        - Review server logs for detailed error messages
        - Try different audio formats if one doesn't work
        """)

if __name__ == "__main__":
    main()