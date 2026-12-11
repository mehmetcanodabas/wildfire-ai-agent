# Stage 1: Build React frontend

FROM node:26.15.0-bookworm-slim AS frontend-build

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./

RUN npm ci

COPY frontend/ ./

RUN npm run build


# Stage 2: Python production environment

FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        libexpat1 \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser

USER appuser

ENV HOME=/home/appuser \
    PATH=/home/appuser/.local/bin:$PATH

WORKDIR /home/appuser/app

COPY --chown=appuser:appuser requirements.txt ./

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser backend/ ./backend/

COPY --chown=appuser:appuser scripts/decoder.py ./scripts/decoder.py

COPY --chown=appuser:appuser data/demo/ ./data/demo/

COPY --chown=appuser:appuser models/wildfire_decoder.pt ./models/wildfire_decoder.pt

COPY --from=frontend-build --chown=appuser:appuser /app/frontend/dist ./frontend/dist

RUN mkdir -p data/.cache

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "backend.api:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "127.0.0.1,10.20.42.145,10.20.26.89,10.20.8.176,10.20.0.176", \
     "--no-access-log"]