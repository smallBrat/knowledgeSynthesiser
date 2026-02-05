# ============================================================================
# Dockerfile - GPU-Optimized LitServe Server
# ============================================================================
# Based on PyTorch official image with CUDA 12.1
# For GPU deployment (cloud or on-premise)

FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH \
    TORCH_HOME=/models \
    HUGGINGFACE_HUB_CACHE=/models/huggingface \
    PIP_NO_CACHE_DIR=1

# Install system dependencies (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libsndfile1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Create models directory
RUN mkdir -p /models/huggingface

# Copy requirements
COPY requirements.txt .

# Install Python dependencies (optimized for GPU)
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# Copy application code
COPY server_litserve.py .
COPY yt_transcribe.py .
COPY summary.py .
COPY chat.py .
COPY flashcards.py .
COPY mm.py .
COPY deepdive.py .
COPY doc_ingest.py .

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose API port
EXPOSE 8000

# Entry point - start server
CMD ["python", "server_litserve.py"]

# ============================================================================
# Build Instructions:
# ============================================================================
# docker build -t lecture-flashcard-api:latest .
# 
# Run locally (with GPU):
# docker run --gpus all -p 8000:8000 \
#   -v $(pwd):/app/data \
#   lecture-flashcard-api:latest
#
# Run with custom model cache:
# docker run --gpus all -p 8000:8000 \
#   -v $(pwd)/models:/models \
#   lecture-flashcard-api:latest
#
# Push to registry:
# docker tag lecture-flashcard-api:latest your-registry/lecture-api:v1
# docker push your-registry/lecture-api:v1
# ============================================================================
