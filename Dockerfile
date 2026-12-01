# ==============================================================================
# Multi-stage Production Dockerfile for Pet Breed Classification Serving API (CPU)
# ==============================================================================

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.12.6-slim-bookworm AS builder

WORKDIR /app

RUN pip install --no-cache-dir uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

# Copy dependency metadata first for optimal layer caching
COPY pyproject.toml uv.lock README.md LICENSE ./

# Install production dependencies without dev packages or project installation
RUN uv sync --frozen --no-dev --no-install-project


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.12.6-slim-bookworm AS runtime

WORKDIR /app

# Install lightweight runtime libraries for image processing and healthchecks
RUN apt-get update && apt-get install --no-install-recommends -y \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create secure non-root system user and cache directory
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser \
    && mkdir -p /app/model_cache \
    && chown -R appuser:appuser /app

# Copy isolated virtual environment from builder
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy application source and project metadata
COPY --chown=appuser:appuser pyproject.toml README.md LICENSE ./
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser data/processed/label_map.json ./data/processed/label_map.json
COPY --chown=appuser:appuser models/resnet50_best.onnx models/resnet50_best_calibration.json models/resnet50_best_transform.json ./models/

# Switch to non-root user
USER appuser

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR="/tmp/matplotlib" \
    PET_BREED_CACHE_DIR="/app/model_cache"

EXPOSE 8000

# Persistent volume for resolved MLflow model artifacts & weights
VOLUME ["/app/model_cache"]

# Native container healthcheck against FastAPI /health endpoint
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "pet_breed_classification.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000"]
