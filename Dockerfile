FROM python:3.10-slim

# Force python stdout/stderr to be unbuffered and disable bytecode files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONOPTIMIZE=1 \
    PORT=8000

WORKDIR /app

# Install system dependencies if any package requires compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY app.py main.py ./
COPY src/ ./src/

# Expose FastAPI default port
EXPOSE 8000

# Run API server
CMD ["python", "main.py"]
