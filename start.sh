#!/usr/bin/env bash
# =============================================================================
# Container entrypoint. Works on both Hugging Face Spaces and Render.com.
# - Launches FastAPI in the background on :8000 (internal only)
# - Waits for FastAPI /health
# - Execs Streamlit in the foreground on ${PORT:-7860}
#     * Render injects PORT=10000
#     * HF Spaces uses 7860 (declared in README frontmatter)
# =============================================================================
set -e

PUBLIC_PORT="${PORT:-7860}"

echo "[start] Launching FastAPI backend on :8000 ..."
uvicorn src.api.server:app \
    --host 0.0.0.0 \
    --port 8000 \
    --log-level info &
FASTAPI_PID=$!

echo "[start] Waiting for FastAPI /health to come up ..."
for i in $(seq 1 60); do
    if curl -sSf http://localhost:8000/health > /dev/null 2>&1; then
        echo "[start] FastAPI healthy after $((i * 2))s"
        break
    fi
    if ! kill -0 "${FASTAPI_PID}" 2>/dev/null; then
        echo "[start] FastAPI process died during startup, aborting."
        exit 1
    fi
    sleep 2
done

echo "[start] Launching Streamlit UI on :${PUBLIC_PORT} ..."
exec streamlit run streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port="${PUBLIC_PORT}" \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
