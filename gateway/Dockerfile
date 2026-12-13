# Build from the repo root: docker build -f gateway/Dockerfile -t genstack/gateway:dev .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 DO_NOT_TRACK=1 PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data CONFIG_PATH=/config/profiles.yaml

WORKDIR /app
COPY genworker/ /app/genworker/
COPY gateway/ /app/gateway/
RUN pip install /app/genworker /app/gateway

RUN useradd --create-home --uid 10001 gateway \
 && mkdir -p /data /config && chown gateway /data
USER gateway

EXPOSE 8080
CMD ["python", "-m", "gateway"]
