# CPU fakes of the llm, image, video and tts services for the e2e on a host without GPU (compose.fake.yaml).
# Build from the repo root: docker build -f services/fake/Dockerfile -t genstack/fake:dev .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 DO_NOT_TRACK=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/genworker:/app/services/image:/app/services/video:/app/services/tts:/app/services/fake

RUN pip install fastapi uvicorn pydantic pyyaml numpy soundfile

WORKDIR /app
COPY genworker/ /app/genworker/
COPY services/image/image_worker/ /app/services/image/image_worker/
COPY services/video/video_worker/ /app/services/video/video_worker/
COPY services/tts/tts_worker/ /app/services/tts/tts_worker/
COPY services/fake/ /app/services/fake/

RUN useradd --create-home --uid 10001 worker \
 && mkdir -p /data && chown worker /data
USER worker

EXPOSE 8000
CMD ["python", "/app/services/fake/fake_worker.py"]
