"""HTTP API for terraria-rag (FastAPI). Same pipeline as ask.py (DEVLOG §59).

    uv run uvicorn api:app --host 127.0.0.1 --port 8000
    curl -s localhost:8000/v1/ask -H 'content-type: application/json' \\
         -d '{"question": "How do I summon the Eye of Cthulhu?"}'

Endpoints:
- POST /v1/ask        answer, status, support signals (signals.py), numbered
                      sources with a "cited" flag; closest pages when the
                      answer is "not found"
- GET  /v1/documents  indexed wiki pages (title, url, chunk count); ?q= filters
                      by title, ?limit= / ?offset= page through
- GET  /v1/health     index build and whether the model server answers
Interactive docs (OpenAPI) at /docs.

The model server is the same as ask.py's (RAG_LLM_URL, default Ollama). One
answer takes ~5 s (fast lookups) to ~1 min; FastAPI runs these plain `def`
endpoints in a thread pool.
"""
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException, Query
from openai import OpenAI
from pydantic import BaseModel, Field

from ask import LLM_TIMEOUT, LLM_URL, build_messages, explain, generate, pick_model, prepare
from signals import answer_signals, closest_pages

LICENSE = "Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["How do I summon the Eye of Cthulhu?"])
    k: int = Field(8, ge=1, le=20, description="wiki chunks given to the model")
    think: bool | None = Field(None, description="reasoning on/off; None = default (on, off for fast lookups)")
    history: bool | None = Field(None, description="include History (changelog) chunks; None = decide from the question")


class Source(BaseModel):
    n: int
    title: str
    section: str
    url: str
    kind: Literal["content", "history", "facts"]
    cited: bool


class Signals(BaseModel):
    title_named: bool
    fact_sources: list[str]
    citation_coverage: float
    cited: list[int]


class Page(BaseModel):
    title: str
    url: str


class AskResponse(BaseModel):
    question: str
    answer: str
    status: Literal["answered", "partial", "not_found"]
    signals: Signals
    sources: list[Source]
    closest_pages: list[Page] = []
    lookup: bool
    model: str
    seconds: float
    budget_forced: bool
    cut_off: bool
    license: str = LICENSE


state = {}


def load():
    """Searcher, FactBook and model client; tests put fakes into `state` first."""
    if "searcher" not in state:
        from facts import open_factbook
        from search import Searcher
        state["searcher"] = Searcher()
        state["book"] = open_factbook(True)
        state["client"] = OpenAI(base_url=LLM_URL, api_key=os.environ.get("RAG_LLM_KEY", "none"),
                                 timeout=LLM_TIMEOUT, max_retries=1)
    return state


@asynccontextmanager
async def lifespan(app):
    load()
    yield


app = FastAPI(title="terraria-rag", version="1.0",
              description="Answers Terraria questions from the Terraria Wiki with a local model, with citations.",
              lifespan=lifespan)


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):
    s = load()
    started = time.time()
    results, lookup = prepare(req.question, s["searcher"], s["book"], k=req.k, history=req.history, think=req.think)
    if not results:
        raise HTTPException(404, "no matching wiki excerpts found")
    think = False if lookup else req.think
    try:
        model = pick_model(s["client"], think=think)
        out = generate(s["client"], model, build_messages(req.question, results, lookup), think)
    except openai.OpenAIError as e:
        raise HTTPException(503, explain(e) or str(e))
    sig = answer_signals(req.question, results, out["answer"])
    sources = [Source(n=n, title=r["title"], section=r["sections"][-1], url=r["url"], kind=r["kind"],
                      cited=n in sig["cited"])
               for n, r in enumerate(results, 1)]
    return AskResponse(
        question=req.question, answer=out["answer"], status=sig["status"],
        signals=Signals(**{k: v for k, v in sig.items() if k != "status"}), sources=sources,
        closest_pages=[Page(**p) for p in closest_pages(results)] if sig["status"] == "not_found" else [],
        lookup=lookup, model=model, seconds=round(time.time() - started, 1),
        budget_forced=out["budget_forced"], cut_off=out["cut_off"])


@app.get("/v1/documents")
def documents(q: str | None = Query(None, description="filter: text the page title contains"),
              limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    s = load()
    if "pages" not in s:
        got = s["searcher"].collection.get(include=["metadatas"])
        pages = {}
        for m in got["metadatas"]:
            p = pages.setdefault(m["title"], {"title": m["title"], "url": m["url"], "chunks": 0})
            p["chunks"] += 1
        s["pages"] = sorted(pages.values(), key=lambda p: p["title"].lower())
    found = [p for p in s["pages"] if not q or q.lower() in p["title"].lower()]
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
