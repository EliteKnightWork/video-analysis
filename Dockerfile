FROM python:3.11-slim

# Runtime libs needed by opencv/onnxruntime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the YOLOX + RTMPose ONNX checkpoints at build time so the
# container needs no network (and no writable cache) when it runs.
# rtmlib caches under $HOME/.cache/rtmlib; keep it world-readable so the
# container also works with an arbitrary --user.
ENV HOME=/opt/cache
RUN mkdir -p /opt/cache && \
    python -c "from rtmlib import Body; Body(mode='balanced', backend='onnxruntime', device='cpu')" && \
    chmod -R a+rX /opt/cache

# Unbuffered stdout so per-frame progress shows up live in docker logs
ENV PYTHONUNBUFFERED=1

COPY detect.py .

ENTRYPOINT ["python", "detect.py"]
