# Build from the repo root: docker build -f services/image/Dockerfile -t genstack/image:dev .
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    MODELS_ROOT=/models \
    DATA_DIR=/data \
    CONFIG_PATH=/config/profiles.yaml \
    PATH="/app/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY genworker/ /app/genworker/
COPY services/image/ /app/services/image/

# Dependencies are installed at build time only; the container never needs network.
RUN uv venv --python 3.12 /app/.venv \
 && uv pip install --python /app/.venv/bin/python \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
      --no-sources /app/genworker /app/services/image \
 && chmod -R a+rX /opt/python /app

RUN useradd --create-home --uid 10001 worker \
 && mkdir -p /data /models /config && chown worker /data
USER worker

EXPOSE 8000
CMD ["python", "-m", "image_worker.main"]
