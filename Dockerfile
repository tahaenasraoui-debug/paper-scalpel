# Stage 1: Build Studio 2.0 React/Vite frontend
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN mkdir -p /build/paper_scalpel/static && npm run build

# Stage 2: Runtime with Python 3.12, TeXLive, Cairo/Pango, FFmpeg & ManimCE
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCALPEL_DATA_DIR=/data \
    SCALPEL_CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    dvisvgm \
    libcairo2 \
    libcairo2-dev \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libpango1.0-dev \
    pkg-config \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY paper_scalpel/ ./paper_scalpel/
COPY parser.py analyzer.py llm_engine.py prompts.py app.py ./
COPY --from=frontend-builder /build/paper_scalpel/static ./paper_scalpel/static

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[server,video]" && \
    mkdir -p /data

EXPOSE 8000

CMD ["scalpel", "serve", "--host", "0.0.0.0", "--port", "8000"]
