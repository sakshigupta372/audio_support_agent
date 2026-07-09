# =============================================================================
# Audio Customer Support Agent
# Dual-platform Docker image: works on Hugging Face Spaces AND Render.com.
# =============================================================================
# Runs two processes inside one container:
#   - FastAPI backend on port 8000  (internal)
#   - Streamlit UI on ${PORT:-7860} (exposed; Render sets PORT, HF uses 7860)
#
# Build args (override with `--build-arg` or in render.yaml / HF Space):
#   WHISPER_MODEL   default 'base' (HF has 16 GB RAM). Set to 'tiny' on
#                   Render free (512 MB RAM) to avoid OOM at model load.
# =============================================================================

FROM python:3.12-slim

# ---- System packages -------------------------------------------------------
# ffmpeg           : required by Whisper to decode uploaded audio (mp3/ogg/...)
# libportaudio2    : lets `sounddevice` import cleanly (recording still won't
#                    work in the cloud, but the app gracefully falls back to
#                    file-upload mode instead of crashing at import time)
# curl             : used by start.sh to poll the FastAPI health endpoint
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libportaudio2 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---- Non-root user (HF Spaces requires UID 1000) ---------------------------
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/user/.cache/huggingface \
    XDG_CACHE_HOME=/home/user/.cache

WORKDIR /home/user/app

# ---- Python dependencies (cached layer) ------------------------------------
COPY --chown=user:user requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ---- Pre-download the Whisper model at build time --------------------------
# Saves ~30s on every cold start. Default 'base' (139 MB) for HF Spaces;
# override with --build-arg WHISPER_MODEL=tiny for Render's 512 MB free tier.
ARG WHISPER_MODEL=base
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "import whisper; whisper.load_model('${WHISPER_MODEL}')"

# ---- Copy source code ------------------------------------------------------
COPY --chown=user:user . .

# Make the start script executable (redundant with +x from git, but safe)
RUN chmod +x start.sh

# ---- Runtime ---------------------------------------------------------------
# Streamlit binds to ${PORT:-7860}. Render injects PORT=10000, HF uses 7860.
EXPOSE 7860

CMD ["./start.sh"]
