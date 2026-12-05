# One image for the API, the web app and the demo seed (DEVLOG §61, §90).

# The web app (web/, React): built to static files, served by the API at /.
FROM docker.io/library/node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Python packages and the embedding model, built in their own stage so the
# final image gets them in one layer each, without uv (DEVLOG §115).
FROM python:3.12-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed PATH="/opt/venv/bin:$PATH"
WORKDIR /app
# Dependencies first (cached unless pyproject/uv.lock change).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
# The embedding model, so the containers start without downloading it. Made
# writable for any user in the same step: the production user (uid 10001)
# and AI Deploy's (uid 42420) both use it, and a later chown/chmod would
# store the whole model a second time.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
    && chmod -R a+rwX /opt/fastembed

FROM python:3.12-slim
ENV FASTEMBED_CACHE_PATH=/opt/fastembed PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=deps /opt/venv /opt/venv
COPY --from=deps /opt/fastembed /opt/fastembed

# A non-root user for production (deploy/compose.prod.yaml runs the API as it,
# with the index in a volume it owns; DEVLOG §93, §106). The local
# deploy/compose.yaml keeps root, since rootless Podman maps the bind-mounted
# data/index to root.
RUN useradd --system --uid 10001 --no-create-home --home-dir /tmp app \
    && mkdir -p /app/data/index && chown app:app /app/data/index

# The code is the terraria_rag package (DEVLOG §108); data lives in /app/data.
COPY terraria_rag/ terraria_rag/
COPY samples/ samples/
COPY scripts/ scripts/
COPY assets/ assets/
COPY --from=web /web/dist web/dist/

EXPOSE 8000
CMD ["uvicorn", "terraria_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
