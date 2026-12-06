# PayLedger Support Resolution Agent, v1.3.0
# python:3.10-slim: the version every test ran on (requirements-lock.txt), without build tools.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    APP_ENV=prod \
    LOG_DIR=/data/logs MEMORY_DIR=/data/memory_store FEEDBACK_PATH=/data/feedback/feedback.jsonl \
    REGISTRY_PATH=/data/adaptations/registry.json

WORKDIR /app

# Dependencies first, so code changes don't invalidate the pip layer. Exact versions from the lock file.
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

# Application code. Which files go in is decided by .dockerignore, not a hand-kept list: v1.2 listed modules one by
# one, and a new module (pii.py) would have been left out and crashed the container at import.
COPY . .

# Run as a non-root user (uid 10001; on Cloud Run the /data volume is mounted with uid=10001;gid=10001 to match).
RUN useradd --create-home --uid 10001 app \
 && mkdir -p /data && chmod +x docker-entrypoint.sh \
 && chown -R app:app /data /app
USER app
VOLUME ["/data"]

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"8501\")}/_stcore/health',timeout=4)"

# Seeds /data, runs the readiness checks (online when a key is set), then starts Streamlit on $PORT.
CMD ["./docker-entrypoint.sh"]
