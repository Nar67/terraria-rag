# terraria-rag

Answer Terraria questions with RAG over the [Terraria Wiki](https://terraria.wiki.gg), using a local model.

- `download.py` downloads the wiki into `text/` as Markdown (`uv run download.py --limit 20` for a quick test).
- `extract.py` converts a wiki page's HTML to Markdown (`uv run extract.py samples/*.html -o /tmp/out`).
- `chunk.py` splits the pages into chunks of at most 512 bge tokens, written to `chunks.jsonl` (`uv run chunk.py`).
- `index.py` embeds the chunks with bge-small into ChromaDB and builds a BM25 index, in `index/` (`uv run index.py`).
- `search.py` searches them: vector, BM25 or hybrid (`uv run search.py "how do I summon the Eye of Cthulhu"`).
- `ask.py` answers questions with the local model from the top chunks, citing wiki pages (`uv run ask.py "how do I summon the Eye of Cthulhu"`).
- `eval.py` scores retrieval (and, with `--answers`, model answers) on the questions in `eval/questions.jsonl` (`uv run eval.py`).
- `api.py` serves the same pipeline over HTTP (`uv run uvicorn api:app --host 127.0.0.1 --port 8000`): `POST /v1/ask` returns the answer, its status (answered / partial / not found), support signals and numbered sources; `GET /v1/documents` lists the indexed pages; `GET /v1/health` checks the index and the model server. Interactive docs at `/docs`; `POST /v1/search` returns the sources only, to compare search modes.
- `dashboard.py` is a Streamlit page on top of the API (`uv run --group ui streamlit run dashboard.py`, API at `RAG_API_URL`, default `http://127.0.0.1:8000`): the answer with clickable citations, its status and support signals, the ranked sources, and hybrid vs dense-only retrieval side by side.

Tests: `uv run pytest` (unit tests for the extraction, chunking, search, answer and eval logic).

The code is licensed under [GPL-3.0](LICENSE). Wiki content, including `samples/`, is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by the Terraria Wiki contributors. It is used for retrieval only, not for training.
