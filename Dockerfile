# --- BUILDER STAGE ---
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/models

WORKDIR /app

# Install compilation headers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment and install dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download the ONNX embedding model into the image (no internet needed at runtime)
RUN mkdir -p /app/models && \
    python -c "from fastembed import TextEmbedding; list(TextEmbedding('sentence-transformers/all-MiniLM-L6-v2').embed(['warmup']))"


# --- RUNNER STAGE ---
FROM python:3.10-slim AS runner

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONOPTIMIZE=1 \
    PORT=8000 \
    PATH="/opt/venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/app/models \
    MALLOC_ARENA_MAX=2 \
    PYTHONMALLOC=malloc \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Copy pre-downloaded embedding model cache
COPY --from=builder /app/models /app/models

# Copy application source files
COPY app.py main.py ./
COPY src/ ./src/

# Create a non-root group and user for security
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -d /app -s /bin/bash appuser && \
    chown -R appuser:appgroup /app

USER appuser

# Expose backend port
EXPOSE 8000

# Healthcheck to satisfy security audits (CKV_DOCKER_2)
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start FastAPI server inside virtual environment
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
