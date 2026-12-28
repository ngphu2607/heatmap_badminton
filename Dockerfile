# Multi-target Dockerfile for Badminton Singles Heatmap (Module 1 Auto-Label + Module 2 Train & ONNX Export)
# Build GPU: docker compose build train-gpu
# Build CPU: docker compose build train-cpu

# ============================================================
# Target 1: NVIDIA GPU (CUDA 12.4 + cuDNN 9 + Python 3.11)
# ============================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime AS gpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
    "opencv-python-headless>=4.8.0" \
    "numpy>=1.24.0,<2.3.0" \
    "ultralytics>=8.3.0" \
    "onnx>=1.15.0" \
    "onnxruntime>=1.17.0"

COPY module1_dataset/ ./module1_dataset/
COPY module2_model/ ./module2_model/
COPY module3_engine/ ./module3_engine/
COPY requirements.txt README.md ./

CMD ["python", "module2_model/train.py", "--dataset", "data/dataset", "--epochs", "50", "--batch-size", "32"]

# ============================================================
# Target 2: CPU-only (Lightweight Python 3.11 for any laptop)
# ============================================================
FROM python:3.11-slim AS cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
    "opencv-python-headless>=4.8.0" \
    "numpy>=1.24.0,<2.3.0" \
    "ultralytics>=8.3.0" \
    "onnx>=1.15.0" \
    "onnxruntime>=1.17.0"

COPY module1_dataset/ ./module1_dataset/
COPY module2_model/ ./module2_model/
COPY module3_engine/ ./module3_engine/
COPY requirements.txt README.md ./

CMD ["python", "module2_model/train.py", "--dataset", "data/dataset", "--epochs", "50", "--batch-size", "32"]
