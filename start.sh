#!/usr/bin/env bash
# =============================================================================
# Container entrypoint for Hugging Face Spaces.
# Launches FastAPI in the background, waits for it to become healthy, then
# hands the foreground process over to Streamlit on port 7860.
# =============================================================================
set -e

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

echo "[start] Launching Streamlit UI on :7860 ..."
exec streamlit run streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port=7860 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
