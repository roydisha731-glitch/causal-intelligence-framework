# ==============================================================================
# Causal Intelligence Framework (CIF) — Production Backend Image
# Build from repository root:
#   docker build -f backend/Dockerfile -t cif-backend:latest .
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONPATH=/app/backend \
    CIF_ENVIRONMENT=production \
    CIF_HOST=0.0.0.0 \
    CIF_PORT=8000 \
    CIF_DATA_ROOT=/var/lib/cif

WORKDIR /app

# Create unprivileged runtime user and persistent storage mount point
RUN groupadd --system cif && \
    useradd --system --gid cif --create-home --home-dir /home/cif cif && \
    mkdir -p /var/lib/cif /tmp/mpl && \
    chown -R cif:cif /var/lib/cif /tmp/mpl

# Install Python dependencies first for layer caching
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend source and default non-secret configuration
COPY configs /app/configs
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/cif /app/backend/cif

RUN chown -R cif:cif /app

USER cif

WORKDIR /app/backend

EXPOSE 8000
VOLUME ["/var/lib/cif"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health/live', timeout=3)" || exit 1

# Single Uvicorn worker preserves in-memory registry & SCM residual coherence.
# Scale horizontally only after migrating registry/job state to a shared database/store.
# Respect Render / cloud platform dynamic PORT while preserving default 8000 locally.
CMD ["sh", "-c", "uvicorn cif.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'"]
