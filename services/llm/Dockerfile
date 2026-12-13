# Build from the repo root: docker build -f services/llm/Dockerfile -t genstack/llm:dev .
# vLLM v0.33.0 (default tag = CUDA 13 build; CUDA 12.9 builds carry an explicit -cu129 suffix).
FROM vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    PIP_NO_CACHE_DIR=1 \
    VLLM_SERVER_DEV_MODE=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    MODELS_ROOT=/models \
    CONFIG_PATH=/config/profiles.yaml \
    MANIFEST_PATH=/config/manifest.yaml \
    PYTHONPATH=/app/genworker

# Kernels are fetched at build time only; the container never needs network.
# `vllm download-kernels` cannot run here: it builds the full vLLM CLI parser, which needs a GPU
# to infer the device ("Failed to infer device type"). It only wraps this FlashInfer command
# (see vllm/entrypoints/cli/download_kernels.py), so call that directly.
RUN FLASHINFER_DISABLE_VERSION_CHECK=1 python3 -m flashinfer download-kernels

# load_profile comes from genworker (pure Python, on PYTHONPATH; pyyaml is already a vLLM dependency).
COPY genworker/ /app/genworker/
COPY services/llm/entrypoint.py /app/entrypoint.py

EXPOSE 8000
ENTRYPOINT ["python3", "/app/entrypoint.py"]
