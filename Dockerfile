# One image for the API, the dashboard and the demo seed (DEVLOG §61).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first (cached unless pyproject/uv.lock change); the dashboard's too.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group ui --no-install-project

# The embedding model, so the containers start without downloading it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY *.py ./
COPY samples/ samples/
COPY scripts/ scripts/
COPY assets/ assets/

EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
