# syntax=docker/dockerfile:1
# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder: install all dependencies into an isolated venv
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build-time system packages (needed by docling, sentence-transformers,
# Pillow, etc.); these do NOT need to be in the final image.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libsndfile1-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Create and activate a dedicated venv so we can copy it cleanly to stage 2.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the packaging metadata first so Docker can cache the layer when
# source code changes but dependencies don't.
COPY pyproject.toml ./
COPY src/gsift/__init__.py src/gsift/__init__.py

# Install all extras required for a self-contained server deployment.
# Using --no-cache-dir keeps layer size down.
RUN pip install --upgrade pip && \
    pip install --no-cache-dir ".[server,mcp]"

# Pre-download the default embedding model so cold starts are instant and
# air-gapped deployments work without network access.
# HF_HOME is set to a predictable path so the runtime stage can copy it.
ENV HF_HOME=/opt/hf-home
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime: minimal image that only carries the venv + app source
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Runtime system libraries required by the installed packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the populated venv from the builder stage.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy the pre-downloaded model cache from the builder stage.
COPY --from=builder /opt/hf-home /opt/hf-home
ENV HF_HOME=/opt/hf-home

# Copy application source and packaging metadata.
COPY src/ /app/src/
COPY pyproject.toml /app/
WORKDIR /app

# Install the package itself into the venv (no deps — already installed in stage 1).
RUN pip install --no-cache-dir --no-deps .

# Persistent data and config are stored outside the container image.
# Mount a host directory or named volume at each path.
VOLUME ["/data", "/config"]

# ── Environment variable configuration surface ────────────────────────────────
# All can be overridden at runtime; none have defaults here so that
# misconfigured deployments fail loudly rather than silently using an
# insecure default.
ENV GSIFT_DATA_DIR=/data
ENV GSIFT_CONFIG_FILE=/config/config.yaml

# GSIFT_API_KEY, GSIFT_ADMIN_API_KEY, GSIFT_CORS_ORIGINS, GSIFT_EMBEDDING_MODEL
# are intentionally left unset — pass them via docker run -e or docker-compose.

# Ensure SIGTERM is forwarded to the Python process (PID 1 issue in containers).
STOPSIGNAL SIGTERM

EXPOSE 8080

# Default: start server and hard-require an API key so containers can never
# accidentally be wide open.  The user can override via CMD.
ENTRYPOINT ["gsift"]
CMD ["serve", "--require-api-key"]
