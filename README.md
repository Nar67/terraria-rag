# terraria-rag

Answer Terraria questions with RAG over the [Terraria Wiki](https://terraria.wiki.gg), using a local model.

**[Case study](docs/CASE_STUDY.md):** what was built, how it's measured (98% right page, ≥ ~89% supported citations on a 141-question set), and what didn't work.

Layout: the code is the `terraria_rag/` package with one command, `rag` (`uv run rag --help`); generated data lives in `data/` (not in git); `deploy/` holds the compose files and Caddy configs; `eval/` the question sets and labels; `web/` the web app; `scripts/` small helpers.

- `rag download` downloads the wiki into `data/text/` as Markdown (`uv run rag download --limit 20` for a quick test).
- `rag sprites` downloads the item sprites the crafting trees show into `data/index/sprites/`, once (~4,000 at one request per second; the wiki refuses hotlinked images). The API serves them at `/sprites/`.
- `rag extract` converts a wiki page's HTML to Markdown (`uv run rag extract samples/*.html -o /tmp/out`).
- `rag chunk` splits the pages into chunks of at most 512 bge tokens, written to `data/chunks.jsonl`.
- `rag index` embeds the chunks with bge-small into ChromaDB and builds a BM25 index, in `data/index/`.
- `rag search` searches them: vector, BM25 or hybrid (`uv run rag search "how do I summon the Eye of Cthulhu"`).
- `rag ask` answers questions with the model from the top chunks, citing wiki pages (`uv run rag ask "how do I summon the Eye of Cthulhu"`). By default it runs in agent mode (`terraria_rag/agent.py`): the model first searches the local index for what the first excerpts miss, keeping only excerpts about each search; `--one-shot` searches once (faster).
- `terraria_rag/pipeline.py` is the answer path shared by `ask`, the API and `eval` (search, fact sources, lookups, prompt), and `terraria_rag/llm.py` talks to the model server (`RAG_LLM_URL`, `RAG_LLM_MODEL`, `RAG_LLM_KEY`, `RAG_LLM_TIMEOUT`).
- `rag eval` scores retrieval (and, with `--answers`, model answers) on the questions in `eval/questions.jsonl`; `rag judge`, `rag compare` and `rag citecheck` grade and compare runs.
- `rag serve` runs the API (`terraria_rag/api.py`, on 127.0.0.1:8000): `POST /v1/ask` returns the answer, its status (answered / partial / not found), support signals, numbered sources and the agent's searches (`"agent": false` for one search); `GET /v1/documents` lists the indexed pages; `GET /v1/health` checks the index and the model server. Interactive docs at `/docs`; `POST /v1/search` returns the sources only, to compare search modes. One answer is written at a time (`RAG_API_MAX_PARALLEL`); others wait up to `RAG_API_QUEUE_WAIT` seconds, then get a 503. With `RAG_LOG_DIR` set it writes structured logs (metrics, usage and cost, security), summarised by `scripts/logstats.py`.
- `web/` is the web app (React + TypeScript, Vite), served by the API at `/` once built (`cd web && npm ci && npm run build`; `npm run dev` for a dev server on :5173 that proxies `/v1` to the API at `RAG_API_URL`, default `http://127.0.0.1:8000`). The answer streams in with clickable citations, its status and support signals, the agent's searches and the ranked sources. Item names link to their crafting tree, and a toggle shows hybrid vs dense-only retrieval side by side.

Tests: `uv run pytest` (unit tests for the extraction, chunking, search, answer and eval logic); `uv run pytest -m e2e` runs backend end-to-end tests: the real API on a demo index built from `samples/`, with a fake OpenAI-compatible model server (`tests/e2e/`).

The code is licensed under [GPL-3.0](LICENSE). Wiki content, including `samples/`, is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by the Terraria Wiki contributors. It is used for retrieval only, not for training.

## Docker / Podman

One image runs the API with the web app, and a demo seed (`Dockerfile`, `deploy/compose.yaml`; run from the project root):

- **Your own index and Ollama on the host:** `docker compose -f deploy/compose.yaml up --build`. With rootless Podman and an Ollama that only listens on 127.0.0.1, add the override: `podman compose -f deploy/compose.yaml -f deploy/compose.podman-host.yaml up --build`.
- **Demo without the wiki download** (index built from the 8 pages in `samples/`): `RAG_INDEX=demo-index docker compose -f deploy/compose.yaml --profile demo run --rm seed`, then `RAG_INDEX=demo-index docker compose -f deploy/compose.yaml up --build`.
- **Ollama in a container too:** `RAG_LLM_URL=http://ollama:11434/v1 docker compose -f deploy/compose.yaml --profile ollama up --build` (pulls qwen3.5:9b and creates the two models from `models/`; CPU by default, `-f deploy/compose.amd.yaml` for an AMD GPU via ROCm).
- **Production** (one server, HTTPS with Caddy, the model on OVH AI Endpoints through a key proxy): `deploy/compose.prod.yaml`; see its header.

Web app on http://127.0.0.1:8000, API docs at `/docs`.

Online, set `RAG_PUBLIC=1`: per-IP limits on questions and searches (`RAG_ASK_LIMIT`, default 20 per hour), generic error messages, a short `/v1/health`, and no `/docs`. Security headers (CSP and others) are always on.
