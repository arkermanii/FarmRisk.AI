# FarmRisk.AI Risk Engine — production image.
#
# Multi-stage build: install deps into a venv, then copy into a slim runtime that
# runs as a non-root user under gunicorn with uvicorn workers.

# ---- builder ---------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System build deps (kept out of the runtime image).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- runtime ---------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FARMRISK_DB=/data/farmrisk.db

# Copy the pre-built virtualenv from the builder.
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY src/ ./src/
COPY data/ ./data/
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Non-root user; owns the mounted data dir where the SQLite DB lives.
RUN useradd --create-home --uid 10001 farmrisk \
    && mkdir -p /data \
    && chown -R farmrisk:farmrisk /app /data
USER farmrisk

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=4s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else sys.exit(1)"

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
# 2 gunicorn workers, each an uvicorn ASGI worker. Tune workers to CPU count.
CMD ["gunicorn", "src.api.main:app", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--workers", "2", "--bind", "0.0.0.0:8000", \
     "--access-logfile", "-", "--error-logfile", "-", "--timeout", "60"]
