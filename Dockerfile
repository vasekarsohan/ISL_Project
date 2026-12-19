FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY frontend/index.html frontend/vite.config.js ./
COPY frontend/src/ src/
RUN npm run build

FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="VaniSetu ISL" \
      org.opencontainers.image.description="React and FastAPI sign recognition and ISL animation service"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 signbridge

WORKDIR /app

COPY requirements.runtime.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --timeout 120 --retries 5 --only-binary=:all: -r requirements.runtime.txt \
    && python -m pip check

COPY signbridge/ signbridge/
COPY models/word/word_motion_v2.joblib models/word/
COPY models/sentence/sentence_motion_v2.joblib models/sentence/full_corpus_motion_v2.joblib models/sentence/
COPY data/production/isl_motion.npz data/production/sentence_motion.npz data/production/sentence_prompts.json data/production/word_vocabulary.json data/production/
COPY reports/model_benchmark/word_results.json reports/model_benchmark/sentence_results.json ./reports/model_benchmark/
COPY --from=frontend /build/dist frontend/dist/

USER signbridge
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/api/health', timeout=3).status == 200"]

CMD ["python", "-m", "uvicorn", "signbridge.web:app", "--host", "0.0.0.0", "--port", "8501"]
