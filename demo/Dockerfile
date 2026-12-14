# Multi-stage 0-cost Hugging Face Spaces Docker build (FastAPI + ONNX INT8 CPU + React/WASM SPA)
# Build context must be the repository root:
#   Local test:  docker build -f demo/Dockerfile -t opengop-demo .
#   HF Spaces:   Copy demo/Dockerfile -> Dockerfile and demo/README_SPACE.md -> README.md at Space root
#                alongside pyproject.toml, LICENSE, NOTICE, src/, and demo/.
FROM node:22-slim AS frontend-builder
WORKDIR /app/demo/frontend
COPY demo/frontend/package.json demo/frontend/package-lock.json* ./
RUN npm ci || npm install
COPY demo/frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENGOP_CPU_THREADS=2 \
    OPENGOP_HF_REPO="" \
    OPENGOP_WASM_HF_REPO="" \
    HF_HOME=/tmp/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces security policy
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user:user pyproject.toml LICENSE NOTICE README.md ./
COPY --chown=user:user src/ ./src/
COPY --chown=user:user demo/backend/ ./demo/backend/
COPY --chown=user:user --from=frontend-builder /app/demo/frontend/dist ./demo/frontend/dist

RUN pip install --no-cache-dir --user -e ".[demo]"
ENV PATH="/home/user/.local/bin:$PATH"

EXPOSE 7860
CMD ["uvicorn", "demo.backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
