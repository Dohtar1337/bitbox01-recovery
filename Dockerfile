FROM python:3.11-slim

LABEL maintainer="BitBox01 Recovery Tool"
LABEL description="BitBox01 password recovery with GPU acceleration, AI-powered generation and web dashboard"

# Prevent Python from buffering stdout/stderr (important for live logging)
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY blockchain.py .
COPY cracker.py .
COPY generator.py .
COPY gpu_engine.py .
COPY server.py .
COPY verify_gpu.py .
COPY static/ static/

# Create directories for mounted volumes (fallback if not mounted)
RUN mkdir -p /app/state /app/candidates

# Expose dashboard port
EXPOSE 3010

# Health check — hit the status API
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:3010/api/status')" || exit 1

# Default: run the server (which orchestrates cracker + generator)
ENTRYPOINT ["python", "server.py"]
CMD ["--config", "/app/config.json"]
