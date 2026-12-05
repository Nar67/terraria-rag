# terraria-rag for OVH AI Deploy (scale to zero; DEVLOG §110).
#
# Built on the main image, with the search index inside (AI Deploy has no
# disk of its own: writes outside attached storage are lost when the app
# sleeps). The build context is a slimmed copy of data/index (Chroma's unused
# full-text tables emptied, 315 -> 169 MB, same search results; DEVLOG §115):
#
#   podman build -t terraria-rag:latest .                       # the main image first
#   uv run python scripts/slim_index.py data/index data/aideploy-index
#   podman build -f deploy/aideploy/Dockerfile -t terraria-rag-aideploy:latest data/aideploy-index
#
# (scripts/aideploy-push.sh does all of this.)
#
# AI Deploy runs containers as UID 42420 (not root) on port 8080, linux/amd64.
# Chroma must write to its index, so the index belongs to that user: set
# while copying, since a chown afterwards would store the index twice.
# The OVH key comes in at run time as RAG_LLM_KEY (set in the AI Deploy app,
# never in the image); the app calls AI Endpoints directly, no key proxy.
FROM localhost/terraria-rag:latest

COPY --chown=42420:42420 . /app/data/index/

ENV HOME=/tmp \
    RAG_PUBLIC=1 \
    RAG_LLM_URL=https://oai.endpoints.kepler.ai.cloud.ovh.net/v1 \
    RAG_LLM_MODEL=qwen3.6-35b-a3b \
    RAG_LLM_STRICT=1 \
    RAG_API_MAX_PARALLEL=4

USER 42420:42420
EXPOSE 8080
# Behind OVH's HTTPS front: trust its X-Forwarded-For so the per-IP limits
# see the client (whether OVH sets it is one of the things to check).
CMD ["uvicorn", "terraria_rag.api:app", "--host", "0.0.0.0", "--port", "8080", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
