<p align="center">
  <img src="web/public/zenith.png" width="88" alt="The Zenith sword sprite">
</p>

<h1 align="center">terraria-rag</h1>

<p align="center"><b>Ask anything about Terraria. Get an answer from the Terraria Wiki, with every fact cited.</b><br>
Hybrid search, an agent that looks up what's missing, crafting trees, MCP tools for any model, and an eval that measures every change.</p>

<p align="center">
  <a href="https://7fcd9f58-f0c2-4091-af8e-34f109e6e0b7.app.gra.ai.cloud.ovh.net"><b>Try it live</b></a> ·
  <a href="docs/CASE_STUDY.md"><b>Case study</b></a> ·
  <a href="#use-the-wiki-index-from-any-model-mcp"><b>Use with your model (MCP)</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a>
</p>

<p align="center">
  <a href="https://github.com/Nar67/terraria-rag/actions/workflows/ci.yml"><img src="https://github.com/Nar67/terraria-rag/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-GPL--3.0-111111?style=flat&colorB=c8a23c" alt="Code: GPL-3.0"></a>
  <img src="https://img.shields.io/badge/python-3.12-111111?style=flat&colorB=c8a23c" alt="Python 3.12">
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/"><img src="https://img.shields.io/badge/wiki%20content-CC%20BY--NC--SA%204.0-111111?style=flat&colorB=c8a23c" alt="Wiki content: CC BY-NC-SA 4.0"></a>
</p>

<p align="center">
  <img src="docs/images/answer.webp" width="820" alt="The web app answering 'What do I need to craft the Terra Blade?': True Night's Edge, True Excalibur and Broken Hero Sword at a Mythril or Orichalcum Anvil, each ingredient with numbered citations, the cited wiki pages below, and a button to the crafting tree">
</p>
<p align="center"><sub>A real answer from the local 9B model. Every fact carries the number of the wiki excerpt it came from.</sub></p>

<p align="center">
  <a href="#why">Why</a> · <a href="#results">Results</a> · <a href="#what-didnt-work">What didn't work</a> · <a href="#how-it-works">How it works</a> · <a href="#quick-start">Quick start</a> · <a href="#commands">Commands</a> · <a href="#api">API</a> · <a href="#use-the-wiki-index-from-any-model-mcp">MCP</a> · <a href="#containers-and-deployment">Deployment</a> · <a href="#privacy-and-security">Privacy</a> · <a href="#license">License</a>
</p>

## Why

Game wikis hold the answers, but spread over infobox tables, recipe lists and
guide pages. A general chatbot answers from memory and gets drop rates,
recipes and game modes wrong. This project answers only from the wiki, says so
when the wiki doesn't cover something, and measures every change before
keeping it.

- **Cited, or it says it doesn't know.** Every fact gets a `[n]` citation to a
  wiki excerpt. Out-of-scope questions get "the wiki excerpts don't cover it"
  plus the closest pages: 9 of 9 refused, none of them wrongly.
- **Reads the wiki the way it's written.** Structure-aware chunking, and
  facts parsed from infoboxes for the game mode asked about. Fixing data the
  model misread brought the biggest gains, more than prompt tweaks or bigger
  models.
- **Follows up on its own.** In agent mode the model searches again for what
  the first excerpts miss, such as a boss's drops or what an item unlocks.
  That raised fully answered multi-hop questions from 50% to 79%.
- **Crafting trees.** Any item's full recipe tree down to raw materials, built
  from the wiki's recipe tables, with sprites, drop chances and where each
  material comes from. Item names in answers link to their tree.
- **Works with your own model.** The search and the fact lookups are also MCP
  tools at `/mcp`, so Claude, Cursor or any MCP client can answer from the
  wiki with its own model, at the cost of a search.
- **Measured, not vibed.** A 141-question golden set, an LLM judge calibrated
  against hand labels, a citation checker, and paired comparisons with
  significance tests. Runs are deterministic at a fixed seed.
- **Runs locally or for cents online.** A local 9B model on Ollama, or OVH AI
  Endpoints in the EU (about $0.005 per answer), on a server that scales to
  zero when nobody visits.

## Results

Baseline `defaults-v4`, agent mode, 141 questions, seed 42. The details,
including how each number is measured, are in the
**[case study](docs/CASE_STUDY.md)**.

| Measure | Local Qwen3.5-9B (Ollama) | qwen3.6-35b-a3b (OVH AI Endpoints) |
|---|---|---|
| Right wiki page in the top 8 | **98%** | 98% |
| Expected facts present in the answer | **96%** | 95% |
| Judged faithful / fully answered | 79% / 94% | 78% / 94%<sup>1</sup> |
| Citations supported by their cited source | **≥ 88%** | not measured |
| Out-of-scope questions refused | 9 of 9 | |
| Median time per answer | 26.9 s | **8.9 s** |
| Cost of a full 141-question run | electricity | $0.69 |

<sub><sup>1</sup> Judged by gemma-4-26b-a4b on OVH. Against the same judge,
the 9B scores 80% / 94%: the two models are within noise of each other.</sub>

## What didn't work

About half of what was tried got measured and dropped. These results stay in
the case study:

| Tried | Measured effect | Why it was dropped |
|---|---|---|
| Cross-encoder rerankers (MiniLM, bge-reranker-base, bge-reranker-v2-m3) | MRR 0.86 → 0.78–0.81 | Trained on web prose: they push out the tables and item lists that hold the answers |
| Larger judge models (Gemma 4 26B, Qwen3.6-27B) | kappa 0.26–0.31 vs 0.30 | The judge's misses are comparison errors, not size |
| Halving the reasoning budget | −29% time, faithful 77 → 74% | Cut-off reasoning spilled into the answer |
| llama.cpp instead of Ollama, blocking "Wait" tokens | Same 77 tokens/s; fully answered 85 → 65% | No speed gain, and answers stopped early |
| Fixed-size and semantic chunking | Evidence in the top 8: 98% → 92% | Lost the guide sections whose headings say what a list is |

## How it works

<p align="center">
  <img src="docs/architecture.png" width="820" alt="Architecture: wiki download and extraction, chunking, embedding and BM25 indexes, hybrid search, fact tools, the agent loop and the answer with citations, then evaluation and judging">
</p>

1. **Download and extract.** The wiki's 4,107 article pages become Markdown, with
   tables and item lists kept intact (`rag download`).
2. **Chunk and index.** Structure-aware chunks of up to 512 tokens, embedded
   with bge-small into ChromaDB, plus a BM25 index (`rag chunk`, `rag index`).
3. **Search.** Hybrid retrieval (vector + BM25 with reciprocal rank fusion, a
   title boost, near-duplicate removal) picks the top 8 excerpts.
4. **Fact tools.** Drops, stats, recipes, spawn conditions and progression,
   parsed from the wiki's infoboxes, go first in the prompt for the game mode
   asked about.
5. **Agent.** The model plans extra searches for what's missing (up to 10
   tool calls), and a filter keeps only excerpts about each search.
6. **Answer.** The answer streams back with `[n]` citations, a status
   (answered / partial / not found) and support signals.

`terraria_rag/pipeline.py` is the single answer path used by the CLI, the API
and the eval. The MCP endpoint (`terraria_rag/mcp_server.py`) offers steps 3
and 4 as tools, plus the crafting trees, and leaves steps 5 and 6 to the
client's model.

<p align="center">
  <img src="docs/images/tree.webp" width="820" alt="The crafting tree for the Terra Blade: True Night's Edge and True Excalibur broken down level by level into bars, ores and souls, with a panel listing the raw materials still needed">
</p>
<p align="center"><sub>The crafting tree tab: eight levels of the Terra Blade recipe, with the raw materials it needs.</sub></p>

## Quick start

You need [uv](https://docs.astral.sh/uv/) and an OpenAI-compatible model
server, for example [Ollama](https://ollama.com) with the models in `models/`.

```sh
uv sync
uv run rag download          # the wiki as Markdown into data/text/ (--limit 20 for a quick test)
uv run rag chunk             # data/chunks.jsonl
uv run rag index             # ChromaDB + BM25 into data/index/
uv run rag ask "How do I summon the Eye of Cthulhu?" --show-sources
```

For the web app, build it once and start the API:

```sh
(cd web && npm ci && npm run build)
uv run rag serve             # http://127.0.0.1:8000
```

No time for the full download? The [container demo](#containers-and-deployment)
builds an index from the 8 pages in `samples/`.

## Commands

Everything runs through one command, `uv run rag <command>` (`uv run rag --help`).

| Command | What it does |
|---|---|
| `rag download` | Downloads the wiki into `data/text/` as Markdown (`--limit 20` for a quick test) |
| `rag sprites` | Downloads the item sprites the crafting trees show into `data/index/sprites/`, once (~4,000 at one request per second; the wiki refuses hotlinked images) |
| `rag extract` | Converts a wiki page's HTML to Markdown (`rag extract samples/*.html -o /tmp/out`) |
| `rag chunk` | Splits the pages into chunks of at most 512 bge tokens → `data/chunks.jsonl` |
| `rag index` | Embeds the chunks with bge-small into ChromaDB and builds a BM25 index in `data/index/` |
| `rag search` | Searches: vector, BM25 or hybrid (`rag search "how do I summon the Eye of Cthulhu"`) |
| `rag ask` | Answers with citations. Agent mode by default (`terraria_rag/agent.py`); `--one-shot` searches once and is faster |
| `rag serve` | Runs the API and the web app on 127.0.0.1:8000 |
| `rag eval` | Scores retrieval, and with `--answers` the answers, on `eval/questions.jsonl` |
| `rag judge` · `rag compare` · `rag citecheck` | Grade runs with an LLM judge, compare two runs paired, check citations |

The model server is set with `RAG_LLM_URL`, `RAG_LLM_MODEL`, `RAG_LLM_KEY` and
`RAG_LLM_TIMEOUT` (`terraria_rag/llm.py`).

Layout: the code is the `terraria_rag/` package; generated data lives in
`data/` (not in git); `deploy/` holds the compose files, Caddy configs and the
OVH AI Deploy setup; `eval/` the question sets and labels; `web/` the web app;
`scripts/` small helpers.

## API

`rag serve` starts the API (`terraria_rag/api.py`). Interactive docs are at
`/docs`.

| Endpoint | Returns |
|---|---|
| `POST /v1/ask` | The answer, its status (answered / partial / not found), support signals, numbered sources and the agent's searches (`"agent": false` for one search) |
| `POST /v1/ask/stream` | The same as Server-Sent Events: searches, sources, reasoning, answer text, then the final result |
| `POST /v1/search` | Only the sources, to compare search modes |
| `POST /v1/feedback` | A thumbs up or down on an answer |
| `GET /v1/documents` | The indexed pages |
| `GET /v1/health` | Index and model server status |

One answer is written at a time (`RAG_API_MAX_PARALLEL`). Other requests wait
up to `RAG_API_QUEUE_WAIT` seconds, then get a 503. With `RAG_LOG_DIR` set,
the API writes structured logs (metrics, usage and cost, security), which
`scripts/logstats.py` summarises. `GET /metrics` serves Prometheus counters
to scrapers inside the hosting network only.

### Use the wiki index from any model (MCP)

The API also serves the index as [MCP](https://modelcontextprotocol.io) tools
at `/mcp` (streamable HTTP, `terraria_rag/mcp_server.py`). Any MCP client
(Claude, Cursor, an agent framework) can then answer Terraria questions with
its own model, using this project's retrieval:

| Tool | Returns |
|---|---|
| `search_wiki` | Hybrid search: wiki excerpts with their URLs, plus infobox facts when the query asks for drops, stats or a recipe |
| `drops`, `stats` | An enemy's or boss's drops or stats, per difficulty |
| `recipe`, `crafting_tree` | How an item is crafted; its whole tree down to raw materials |
| `spawn_conditions`, `progression`, `bosses` | What makes something spawn; what a boss unlocks and what comes next; the boss list |

No tool calls a language model, so a call costs only a search. Each call
counts against the per-IP search limit and is logged per tool
(`scripts/logstats.py`, `rag_mcp_tool_calls_total` in `/metrics`). Online,
requests from a browser origin are refused unless it is listed in
`RAG_MCP_ORIGINS`. Example for Claude Code:

```bash
claude mcp add --transport http terraria https://7fcd9f58-f0c2-4091-af8e-34f109e6e0b7.app.gra.ai.cloud.ovh.net/mcp
```

The live app sleeps when idle. A client that connects while it sleeps gets an
error at once and shows the server as failed; the app is awake 20–50 s later,
so reconnect then (in Claude Code: `/mcp`, pick `terraria`, reconnect), or
open the website first. Locally, use `http://127.0.0.1:8000/mcp`.

The web app (`web/`, React + TypeScript, Vite) is served at `/` once built.
For development, `npm run dev` starts a server on :5173 that proxies `/v1` to
`RAG_API_URL` (default `http://127.0.0.1:8000`). Answers stream in with
clickable citations, support signals, the agent's searches and the ranked
sources. A toggle shows hybrid and dense-only retrieval side by side.

## Containers and deployment

One image runs the API with the web app (`Dockerfile`, `deploy/compose.yaml`).
Run these from the project root:

- **Your own index and Ollama on the host:**
  `docker compose -f deploy/compose.yaml up --build`. With rootless Podman
  and an Ollama that only listens on 127.0.0.1, add the override:
  `podman compose -f deploy/compose.yaml -f deploy/compose.podman-host.yaml up --build`.
- **Demo without the wiki download** (index built from the 8 pages in `samples/`):
  `RAG_INDEX=demo-index docker compose -f deploy/compose.yaml --profile demo run --rm seed`,
  then `RAG_INDEX=demo-index docker compose -f deploy/compose.yaml up --build`.
- **Ollama in a container too:**
  `RAG_LLM_URL=http://ollama:11434/v1 docker compose -f deploy/compose.yaml --profile ollama up --build`
  (pulls qwen3.5:9b and creates the two models from `models/`; CPU by
  default, `-f deploy/compose.amd.yaml` for an AMD GPU via ROCm).
- **Always-on server** (HTTPS with Caddy, the model on OVH AI Endpoints
  through a key proxy): `deploy/compose.prod.yaml` (see its header) and the
  checklist in `deploy/VPS.md`.
- **Scale to zero on OVH AI Deploy** (how the live demo runs):
  `deploy/aideploy/STEPS.md`. The app sleeps about 6 minutes after the last
  visit, and the first visit after that waits roughly a minute while it
  wakes up (MCP clients get an error meanwhile: reconnect once it is up).
  `scripts/aideploy-push.sh` builds, pushes and rolls out a new image and
  checks that the site and `/mcp` answer.

## Privacy and security

- Questions go to the model server together with the wiki excerpts. The app
  doesn't store questions unless `RAG_LOG_QUESTIONS=1`; even then they are
  kept 14 days.
- Logs keep counts, timings, token use and feedback. Client IPs appear only
  as a hash whose salt changes every day.
- Online, set `RAG_PUBLIC=1`. That turns on per-IP limits on questions and
  searches (`RAG_ASK_LIMIT`, default 20 per hour), a daily answer cap
  (`RAG_DAILY_ANSWERS`, default 500),
  generic error messages and a short `/v1/health`, and turns off `/docs`.
  MCP tool calls count against the search limit, and `/mcp` refuses
  requests from browser origins not listed in `RAG_MCP_ORIGINS`.
  Security headers (CSP and others) are always on.
- The model key never sits in the image or the repo. Locally a key proxy
  reads it from a Podman secret.

## Tests

```sh
uv run ruff check        # lint
uv run mypy              # type check (terraria_rag/)
uv run pytest            # unit tests: extraction, chunking, search, answers, MCP tools, eval logic
uv run pytest -m e2e     # the real API on a demo index with a fake model server (~15 s)
cd web && npm test       # web app
```

CI ([GitHub Actions](.github/workflows/ci.yml)) runs all of these, plus the web lint and build, on every push.

## License

The code is licensed under [GPL-3.0](LICENSE). Wiki content, including
`samples/`, is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
by the Terraria Wiki contributors. It is used for retrieval only, not for
training. Game art © Re-Logic.
