# =============================================================================
# Audio Customer Support Agent - Hugging Face Spaces (Docker SDK)
# =============================================================================
# Runs two processes inside one container:
#   - FastAPI backend on port 8000 (internal)
#   - Streamlit UI on port 7860   (exposed to HF, this is what visitors see)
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

# ---- Pre-download Whisper 'base' model at build time -----------------------
# Saves ~30s on every cold start. Model is ~139 MB.
RUN python -c "import whisper; whisper.load_model('base')"

# ---- Copy source code ------------------------------------------------------
COPY --chown=user:user . .

# Make the start script executable
RUN chmod +x start.sh

# ---- Runtime ---------------------------------------------------------------
# Hugging Face Spaces maps public traffic to app_port (see README frontmatter).
EXPOSE 7860

CMD ["./start.sh"]
