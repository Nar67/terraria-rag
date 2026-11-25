"""HTTP API for terraria-rag (FastAPI). Same pipeline as ask.py (DEVLOG §59).

    uv run uvicorn api:app --host 127.0.0.1 --port 8000
    curl -s localhost:8000/v1/ask -H 'content-type: application/json' \\
         -d '{"question": "How do I summon the Eye of Cthulhu?"}'

Endpoints:
- POST /v1/ask        answer, status, support signals (signals.py), numbered
                      sources with a "cited" flag; closest pages when the
                      answer is "not found"; the items it names that have a
                      crafting tree; mode = hybrid / vector / bm25;
                      agent mode by default ("agent": false = one search)
- POST /v1/ask/stream the same answer as Server-Sent Events, as it is written:
                      "search" (each agent search), "sources", "reasoning"
                      and "answer" (text as it comes), then "done" with the
                      /v1/ask JSON, or "error" with status and detail
- POST /v1/search     the sources only, no model (compare search modes)
- GET  /v1/tree/{item} an item's crafting tree down to raw materials (JSON,
                      or ?format=html for the drawn page; trees.py)
- GET  /v1/documents  indexed wiki pages (title, url, chunk count); ?q= filters
                      by title, ?limit= / ?offset= page through
- GET  /v1/health     index build and whether the model server answers
Interactive docs (OpenAPI) at /docs.

The model server is the same as ask.py's (llm.py: RAG_LLM_URL, default
Ollama), and so is the answer path (pipeline.py). One answer takes ~5 s (fast
lookups) to ~1 min; FastAPI runs these plain `def` endpoints in a thread pool.
Only RAG_API_MAX_PARALLEL answers (default 1) are written at once; others wait
up to RAG_API_QUEUE_WAIT s (default 120), then get a 503 with Retry-After. A
client that disconnects doesn't stop its answer.
"""
import json
import os
import queue
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from llm import LLM_URL, explain, generate, make_client, pick_model
from pipeline import build_messages, prepare
from signals import answer_signals, closest_pages
from trees import MAX_DEPTH, ItemFinder, as_html, build, crafting_recipes, find_item, item_id_names, load_recipes, raw_materials

LICENSE = "Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0"
# Answers written at once (RAG_API_MAX_PARALLEL, default 1: one local GPU) and
# how long a request waits for a free slot (RAG_API_QUEUE_WAIT seconds).
MAX_PARALLEL = int(os.environ.get("RAG_API_MAX_PARALLEL", "1"))
QUEUE_WAIT = float(os.environ.get("RAG_API_QUEUE_WAIT", "120"))
GENERATING = threading.BoundedSemaphore(MAX_PARALLEL)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["How do I summon the Eye of Cthulhu?"])
    k: int = Field(8, ge=1, le=20, description="wiki chunks given to the model")
    think: bool | None = Field(None, description="reasoning on/off; None = default (on, off for fast lookups)")
    history: bool | None = Field(None, description="include History (changelog) chunks; None = decide from the question")
    mode: Literal["hybrid", "vector", "bm25"] = Field("hybrid", description="search: hybrid (default), dense-only or keyword-only")
    agent: bool = Field(True, description="the model searches the local index for what is missing (agent.py); "
                                          "false = one search with the question (faster)")


class Source(BaseModel):
    n: int
    title: str
    section: str
    url: str
    kind: Literal["content", "history", "facts"]
    cited: bool = False


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(8, ge=1, le=20)
    history: bool | None = None
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


class SearchResponse(BaseModel):
    question: str
    mode: str
    lookup: bool
    sources: list[Source]


class Signals(BaseModel):
    title_named: bool
    fact_sources: list[str]
    citation_coverage: float
    cited: list[int]


class Page(BaseModel):
    title: str
    url: str


class ItemMention(BaseModel):
    item: str
    start: int = Field(description="answer[start:end] names the item (may be a plural)")
    end: int


class AskResponse(BaseModel):
    question: str
    answer: str
    status: Literal["answered", "partial", "not_found"]
    signals: Signals
    sources: list[Source]
    closest_pages: list[Page] = []
    lookup: bool
    searches: list[str] = Field([], description="the agent's own searches after the first one")
    model: str
    seconds: float
    budget_forced: bool
    cut_off: bool
    items: list[ItemMention] = Field([], description="the first mention of each item with a crafting tree "
                                                     "(GET /v1/tree/{item}) in the answer")
    crafting_trees: list[str] = Field([], description="the items whose tree answers the question: the recipe "
                                                      "looked up, or an item a crafting question names")
    license: str = LICENSE


class TreeResponse(BaseModel):
    item: str
    tree: dict = Field(description='{"item", "amount", "station", "alternatives", "children"} down to raw materials')
    raw_materials: dict[str, int]


state = {}


def load():
    """Searcher, FactBook and model client; tests put fakes into `state` first."""
    if "searcher" not in state:
        from facts import open_factbook
        from search import Searcher
        state["searcher"] = Searcher()
        state["book"] = open_factbook(True)
        state["client"] = make_client()
        try:
            state["recipes"] = load_recipes()
        except FileNotFoundError:  # an index without facts.json: no crafting trees
            state["recipes"] = None
    return state


# A question about making an item: its crafting tree answers it.
CRAFTING_QUESTION = re.compile(r"\b(craft\w*|make|made|making|recipes?|ingredients?|build|obtain|"
                               r"how (?:do|can|to) (?:i |you )?get)\b", re.I)


def item_finder(s):
    """The ItemFinder for answers (None without recipe data), made on first use."""
    if "finder" not in s:
        if s.get("recipes"):
            ids = s["searcher"].collection.get(where={"title": "Item IDs"}, include=["documents"])["documents"]
            s["finder"] = ItemFinder(s["recipes"], [p["title"] for p in page_list(s)] + sorted(item_id_names(ids)))
        else:
            s["finder"] = None
    return s["finder"]


def tree_links(question, results, answer_text, finder):
    """(items, crafting_trees) of an answer (see AskResponse)."""
    if finder is None:
        return [], []
    first = {}
    for s, e, item in finder.mentions(answer_text):
        first.setdefault(item, ItemMention(item=item, start=s, end=e))
    items = list(first.values())  # dicts keep insertion order: by first mention
    named = [m.item for m in items]
    focus = [r["id"].split(":", 2)[2] for r in results if r["id"].startswith("facts:recipe:")]
    if CRAFTING_QUESTION.search(question):
        focus += [i for i in finder.named(question, ignore_case=True) if i in named]
    return items, [i for i in dict.fromkeys(focus) if i in finder.items]


@asynccontextmanager
async def lifespan(app):
    load()
    yield


app = FastAPI(title="terraria-rag", version="1.0",
              description="Answers Terraria questions from the Terraria Wiki with a local model, with citations.",
              lifespan=lifespan)


def _source(n, r, cited=False):
    return Source(n=n, title=r["title"], section=r["sections"][-1], url=r["url"], kind=r["kind"], cited=cited)


def answer(req, emit=lambda event, data: None):
    """The /v1/ask answer. emit(event, data) is called as it is made: "search"
    for each agent search after the first, "sources" before the model writes,
    "reasoning" and "answer" with text as it comes (used by /v1/ask/stream).
    Raises HTTPException (404 nothing found, 503 busy or model server down)."""
    s = load()
    started = time.time()
    # One local GPU: answers beyond MAX_PARALLEL wait for a slot, and past
    # QUEUE_WAIT get a 503 instead of timing out on the model server (§68).
    # The slot covers the agent's searches too: planning them uses the model.
    if not GENERATING.acquire(timeout=QUEUE_WAIT):
        raise HTTPException(503, f"busy: {MAX_PARALLEL} answer(s) being written; try again shortly",
                            headers={"Retry-After": "30"})
    searches = []

    def on_search(query, found):
        searches.append(query)
        if len(searches) > 1:  # the first search is the question itself
            emit("search", {"query": query, "pages": list(dict.fromkeys(r["title"] for r in found))})
    try:
        agent = None
        if req.agent:
            agent = {"client": s["client"], "planner": pick_model(s["client"], think=False), "on_search": on_search}
        results, lookup = prepare(req.question, s["searcher"], s["book"], k=req.k, mode=req.mode,
                                  history=req.history, think=req.think, agent=agent)
        if not results:
            raise HTTPException(404, "no matching wiki excerpts found")
        emit("sources", {"lookup": lookup, "sources": [_source(n, r).model_dump() for n, r in enumerate(results, 1)]})
        think = False if lookup else req.think
        model = pick_model(s["client"], think=think)
        out = generate(s["client"], model, build_messages(req.question, results, lookup), think,
                       on_reasoning=lambda text: emit("reasoning", {"text": text}),
                       on_answer=lambda text: emit("answer", {"text": text}))
    except openai.OpenAIError as e:
        raise HTTPException(503, explain(e) or str(e)) from e
    finally:
        GENERATING.release()
    sig = answer_signals(req.question, results, out["answer"])
    return AskResponse(
        question=req.question, answer=out["answer"], status=sig["status"],
        signals=Signals(**{k: v for k, v in sig.items() if k != "status"}),
        sources=[_source(n, r, n in sig["cited"]) for n, r in enumerate(results, 1)],
        closest_pages=[Page(**p) for p in closest_pages(results)] if sig["status"] == "not_found" else [],
        lookup=lookup, searches=searches[1:], model=model, seconds=round(time.time() - started, 1),
        budget_forced=out["budget_forced"], cut_off=out["cut_off"],
        **dict(zip(("items", "crafting_trees"), tree_links(req.question, results, out["answer"], item_finder(s)))))


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return answer(req)


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/v1/ask/stream")
def ask_stream(req: AskRequest):
    """The /v1/ask answer as Server-Sent Events while it is written (see the
    module docstring). The answer runs in a worker thread; like /v1/ask, a
    client that disconnects doesn't stop it."""
    events = queue.Queue()

    def work():
        try:
            events.put(("done", answer(req, lambda event, data: events.put((event, data))).model_dump()))
        except HTTPException as e:
            events.put(("error", {"status": e.status_code, "detail": e.detail}))
        except Exception as e:  # noqa: BLE001  (report it to the client instead of hanging the stream)
            events.put(("error", {"status": 500, "detail": str(e)}))
        events.put(None)
    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (item := events.get()) is not None:
            yield _sse(*item)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/v1/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """The sources /v1/ask would give the model, without asking it: cheap, for
    comparing search modes (the dashboard's hybrid vs dense-only view)."""
    s = load()
    results, lookup = prepare(req.question, s["searcher"], s["book"], k=req.k, mode=req.mode, history=req.history)
    return SearchResponse(question=req.question, mode=req.mode, lookup=lookup,
                          sources=[_source(n, r) for n, r in enumerate(results, 1)])


@app.get("/v1/tree/{item:path}", response_model=TreeResponse)
def tree(item: str, amount: int = Query(1, ge=1, le=9999), depth: int = Query(MAX_DEPTH, ge=1, le=MAX_DEPTH),
         format: Literal["json", "html"] = "json"):
    """An item's crafting tree from the wiki's recipe tables (trees.py), down to
    raw materials; format=html is the same page as the dashboard's tree tab."""
    recipes = load().get("recipes")
    if not recipes:
        raise HTTPException(404, "no recipe data in this index (facts.json)")
    name = find_item(item, recipes)
    if not crafting_recipes(name, recipes):
        raise HTTPException(404, f"no crafting recipe for {item!r}")
    if format == "html":
        return HTMLResponse(as_html(name, recipes, amount, depth))
    node = build(name, recipes, amount, depth)
    return TreeResponse(item=name, tree=node, raw_materials=raw_materials(node))


def page_list(s):
    """The indexed pages ({"title", "url", "chunks"}, by title), read once."""
    if "pages" not in s:
        got = s["searcher"].collection.get(include=["metadatas"])
        pages = {}
        for m in got["metadatas"]:
            p = pages.setdefault(m["title"], {"title": m["title"], "url": m["url"], "chunks": 0})
            p["chunks"] += 1
        s["pages"] = sorted(pages.values(), key=lambda p: p["title"].lower())
    return s["pages"]


@app.get("/v1/documents")
def documents(q: str | None = Query(None, description="filter: text the page title contains"),
              limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    found = [p for p in page_list(load()) if not q or q.lower() in p["title"].lower()]
    return {"total": len(found), "offset": offset, "pages": found[offset:offset + limit]}


@app.get("/v1/health")
def health():
    s = load()
    meta = s["searcher"].collection.metadata or {}
    try:
        models = [m.id for m in s["client"].models.list().data]
        model_server = {"url": LLM_URL, "ok": True, "models": models}
    except openai.OpenAIError as e:
        model_server = {"url": LLM_URL, "ok": False, "error": explain(e) or str(e)}
    return {"status": "ok" if model_server["ok"] else "degraded",
            "index": {"build": meta.get("build"), "embedding_model": meta.get("model"),
                      "chunks": s["searcher"].collection.count()},
            "model_server": model_server}
