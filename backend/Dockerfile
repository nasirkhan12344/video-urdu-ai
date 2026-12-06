FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WORK_DIR=/var/lib/video-urdu-ai/work \
    HF_HOME=/var/lib/video-urdu-ai/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the Faster-Whisper model into the image so the first transcription
# does not need a runtime download. Runs as root; the chown below makes the
# cache readable by the app user. WHISPER_MODEL defaults to "base".
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"

COPY --chown=app:app app.py .
RUN mkdir -p /var/lib/video-urdu-ai/work /var/lib/video-urdu-ai/hf-cache && chown -R app:app /var/lib/video-urdu-ai

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=3)"
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
