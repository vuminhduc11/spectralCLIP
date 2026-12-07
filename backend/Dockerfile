# SpectralCLIP backend (FastAPI + PyTorch). Build context = repo root:
#   docker build -f backend/Dockerfile -t spectralclip-backend .
#
# The CUDA-enabled torch wheel runs on GPU when the container is started with
# `--gpus all` (needs the NVIDIA Container Toolkit on the host) and transparently
# falls back to CPU otherwise -- the app selects the device at runtime.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

# Minimal system libs (rasterio/pyproj ship their own GDAL/PROJ via wheels).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) PyTorch (CUDA 12.4 wheels; also run on CPU). Pinned to the project's range.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
        "torch>=2.4.1,<2.6" "torchvision>=0.19"

# 2) The rest of the dependencies, then the package itself.
COPY requirements.txt pyproject.toml ./
RUN pip install -r requirements.txt
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps -e .

EXPOSE 8000
CMD ["uvicorn", "spectralclip.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
