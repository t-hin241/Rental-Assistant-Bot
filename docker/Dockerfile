# syntax=docker/dockerfile:1
# Serving image (Stage 10): gateway + orchestrator + policy retrieval
# in one process. It is also the all-in-one deploy profile: no torch, no CUDA.
#
#   docker build -f docker/Dockerfile -t rental-assistant:local .
#   docker build -f docker/Dockerfile --build-arg BAKE_MODELS=1 -t rental-assistant:baked .

FROM python:3.11-slim AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /venv
COPY requirements/runtime.txt requirements/serve-cpu.txt /tmp/req/
RUN /venv/bin/pip install -r /tmp/req/serve-cpu.txt

FROM python:3.11-slim AS runtime
ARG BAKE_MODELS=0
ARG RETRIEVAL_MODEL=e5-small
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app/.cache
COPY --from=deps /venv /venv
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    RETRIEVAL_MODEL=$RETRIEVAL_MODEL
WORKDIR /app
COPY --chown=app:app shared/ shared/
COPY --chown=app:app services/ services/
COPY --chown=app:app data/policies/ data/policies/
COPY --chown=app:app data/fixtures/ data/fixtures/
COPY --chown=app:app data/size/ data/size/
USER app
# Optionally download the embedding model at build time (no cold-start download).
RUN if [ "$BAKE_MODELS" = "1" ]; then python -c "from services.retrieval.embedding import CANDIDATES, OnnxEmbedder; OnnxEmbedder(CANDIDATES['$RETRIEVAL_MODEL'])"; fi
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"
CMD ["uvicorn", "services.gateway.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "20"]
