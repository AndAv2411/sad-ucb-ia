# Imagen del servicio de IA para el despliegue final (Cloud Run, con SAD_UCB_IA_LLM_PROVEEDOR=gemini).
#
#   docker build -t sad-ucb-ia .
#   docker run -p 8000:8080 -e SAD_UCB_IA_DATABASE_URL=... -e SAD_UCB_IA_LLM_PROVEEDOR=gemini \
#     -e SAD_UCB_IA_GEMINI_CLAVE=... sad-ucb-ia
#
# El modelo de embeddings se descarga al construir y queda dentro de la imagen: si se bajara al arrancar, cada
# arranque en frío de Cloud Run pagaría la descarga (~120 MB) y dependería de Hugging Face.

# --- Etapa de build: dependencias con uv, exactamente las de uv.lock ---
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY app ./app
ENV FASTEMBED_CACHE_PATH=/app/modelos
RUN .venv/bin/python -c "from app.config import Configuracion; from fastembed import TextEmbedding; \
TextEmbedding(model_name=Configuracion().modelo_embeddings)"

# --- Etapa de runtime ---
FROM python:3.12-slim
WORKDIR /app

RUN useradd --system --create-home --home-dir /app appuser
COPY --from=build --chown=appuser:appuser /app /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/app/modelos PYTHONUNBUFFERED=1
# Cloud Run pasa el puerto en PORT (8080 por defecto).
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
