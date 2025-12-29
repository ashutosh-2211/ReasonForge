FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for compilation
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies using uv
ENV UV_SYSTEM_PYTHON=1
ENV UV_HTTP_TIMEOUT=300
RUN uv pip install -r pyproject.toml

# Copy application code
COPY serve.py /app/serve.py

# Set environment
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8000

# Run with Ray Serve
CMD ["python", "serve.py"]
