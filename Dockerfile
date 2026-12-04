# One image for the API, the web app and the demo seed (DEVLOG §61, §90).

# The web app (web/, React): built to static files, served by the API at /.
FROM docker.io/library/node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first (cached unless pyproject/uv.lock change).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The embedding model, so the containers start without downloading it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

# A non-root user for production (compose.prod.yaml runs the API as it, with
# the index in a volume it owns; DEVLOG §93, §106). Local compose.yaml keeps
# root, since rootless Podman maps the bind-mounted ./index to root.
RUN useradd --system --uid 10001 --no-create-home --home-dir /tmp app \
    && chown -R app:app /opt/fastembed && mkdir -p /app/index && chown app:app /app/index

COPY *.py ./
COPY samples/ samples/
COPY scripts/ scripts/
COPY assets/ assets/
COPY --from=web /web/dist web/dist/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
