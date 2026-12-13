# Build from the repo root: docker build -f services/tts/Dockerfile -t genstack/tts:dev .
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    MODELS_ROOT=/models \
    DATA_DIR=/data \
    CONFIG_PATH=/config/profiles.yaml \
    PATH="/app/.venv/bin:$PATH"

# ffmpeg encodes mp3; sox is imported by qwen-tts; libsndfile for soundfile.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg sox libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.18 /uv /usr/local/bin/uv

WORKDIR /app
COPY genworker/ /app/genworker/
COPY services/tts/ /app/services/tts/

# Dependencies come from services/tts/uv.lock (own environment: transformers 4.57.3, torch cu130);
# installed at build time only, the container never needs network.
RUN UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --project /app/services/tts --python 3.12 \
      --frozen --no-dev --no-editable \
 && chmod -R a+rX /opt/python /app

RUN useradd --create-home --uid 10001 worker \
 && mkdir -p /data /models /config && chown worker /data
USER worker

EXPOSE 8000
CMD ["python", "-m", "tts_worker.main"]
