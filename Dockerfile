FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Tạo người dùng không phải root
RUN useradd -m -u 1000 drowsy

WORKDIR /app

COPY requirements-service.txt requirements-edge.txt ./
RUN pip install --no-cache-dir \
    numpy>=1.24 opencv-python-headless>=4.8 PyYAML>=6.0 \
    -r requirements-service.txt -r requirements-edge.txt

COPY configs ./configs
COPY drowsy ./drowsy

RUN mkdir -p /app/profiles /app/reports /app/models /app/clips \
    && chown -R drowsy:drowsy /app

USER drowsy

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "drowsy.service", "--host", "0.0.0.0", "--port", "8000", "--backend", "onnx"]
