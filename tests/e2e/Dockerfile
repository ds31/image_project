# Build from the repo root: docker build -f tests/e2e/Dockerfile -t genstack/e2e:dev .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install pytest httpx soundfile
WORKDIR /e2e
COPY tests/e2e/ /e2e/
CMD ["pytest", "-v", "-p", "no:cacheprovider", "test_e2e.py"]
