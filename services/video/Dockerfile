# Build from the repo root: docker build -f services/video/Dockerfile -t genstack/video:dev .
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

COPY --from=ghcr.io/astral-sh/uv:0.8.18 /uv /usr/local/bin/uv

WORKDIR /app
# Workspace root: the lock lives here. gateway/ is a workspace member, uv needs only its pyproject.
COPY pyproject.toml uv.lock /app/
COPY gateway/pyproject.toml /app/gateway/pyproject.toml
COPY genworker/ /app/genworker/
COPY services/video/ /app/services/video/

# Exact versions from the root uv.lock (torch cu130 comes from the pinned index recorded in the
# lock, so no --index-strategy is needed). Installed at build time only; no network at run time.
RUN UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --python 3.12 --frozen --no-dev --no-editable \
      --package video-worker \
 && chmod -R a+rX /opt/python /app

RUN useradd --create-home --uid 10001 worker \
 && mkdir -p /data /models /config && chown worker /data
USER worker

EXPOSE 8000
CMD ["python", "-m", "video_worker.main"]
