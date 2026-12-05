"""HTTP API for terraria-rag (FastAPI). Same pipeline as ask.py (DEVLOG §59).

    uv run rag serve                       # = uvicorn terraria_rag.api:app --host 127.0.0.1 --port 8000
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
                      /v1/ask JSON, or "error" with status and detail; after
                      "done", "followups" with suggested next questions
                      (followups.py; in /v1/ask they are in the JSON)
- POST /v1/search     the sources only, no model (compare search modes)
- GET  /v1/tree/{item} an item's crafting tree down to raw materials (JSON,
                      or ?format=html for the drawn page; trees.py)
- GET  /v1/items     every item with a crafting tree (names, sorted)
- GET  /v1/documents  indexed wiki pages (title, url, chunk count); ?q= filters
                      by title, ?limit= / ?offset= page through
- GET  /v1/health     index build and whether the model server answers
- /mcp                the index as MCP tools for any model (mcp_server.py,
                      DEVLOG §118): search_wiki, the fact lookups and the
                      crafting trees; no model calls; streamable HTTP
Interactive docs (OpenAPI) at /docs. The web app (web/, React) is served at /
once built (`npm run build` in web/ writes web/dist; DEVLOG §90).

The model server is the same as ask.py's (llm.py: RAG_LLM_URL, default
Ollama), and so is the answer path (pipeline.py). One answer takes ~5 s (fast
lookups) to ~1 min; FastAPI runs these plain `def` endpoints in a thread pool.
Only RAG_API_MAX_PARALLEL answers (default 1) are written at once; others wait
up to RAG_API_QUEUE_WAIT s (default 120), then get a 503 with Retry-After, and
past RAG_API_MAX_QUEUE waiting (default 4) the 503 comes at once. A streamed
answer stops when its client disconnects (/v1/ask's doesn't).

Online (DEVLOG §93): RAG_PUBLIC=1 turns on per-IP limits (RAG_ASK_LIMIT,
default 20 questions per hour; RAG_SEARCH_LIMIT, default 200 per hour; "N/S"
= N per S seconds, "0" = off), a daily cap on answers for the whole site
(RAG_DAILY_ANSWERS, default 500 per UTC day; a hosted model costs per token),
generic error messages, a /v1/health without
the model server's details, and no /docs. Every response gets security
headers (CSP, nosniff, frame and referrer policy). Behind a reverse proxy,
start uvicorn with --forwarded-allow-ips set to the proxy's address so the
limits see the client's IP.
"""
import base64
import contextvars
import hashlib
import json
import logging
import os
import queue
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import openai
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders
from starlette.routing import Route

from . import metrics, obs, trees
from .followups import crafted_names
from .followups import suggest as suggest_followups
from .llm import LLM_URL, explain, generate, make_client, pick_model
from .mcp_server import Endpoint, build_server
from .pipeline import build_messages, prepare
from .signals import answer_signals, closest_pages
from .trees import (
    MAX_DEPTH,
    SPRITES_DIR,
    ItemFinder,
    as_html,
    build,
    crafting_recipes,
    find_item,
    item_id_names,
    load_obtained,
    load_recipes,
    load_shops,
    raw_materials,
)

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
LICENSE = "Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0"
# Answers written at once (RAG_API_MAX_PARALLEL, default 1: one local GPU) and
# how long a request waits for a free slot (RAG_API_QUEUE_WAIT seconds).
MAX_PARALLEL = int(os.environ.get("RAG_API_MAX_PARALLEL", "1"))
QUEUE_WAIT = float(os.environ.get("RAG_API_QUEUE_WAIT", "120"))
GENERATING = threading.BoundedSemaphore(MAX_PARALLEL)
MAX_QUEUE = int(os.environ.get("RAG_API_MAX_QUEUE", "4"))  # answers waiting for a slot
PUBLIC = os.environ.get("RAG_PUBLIC", "") not in ("", "0")
log = logging.getLogger("rag.api")


class RateLimit:
    """At most `n` calls per `window` seconds per key (a client IP); n=0 = no limit."""

    def __init__(self, spec, clock=time.monotonic):
        n, _, window = spec.partition("/")
        self.n, self.window, self.clock = int(n), float(window or 3600), clock
        self.calls = defaultdict(deque)
        self.lock = threading.Lock()

    def wait(self, key):
        """0 if this call is allowed (and counts it), else seconds until one is."""
        if not self.n:
            return 0
        now = self.clock()
        with self.lock:
            if len(self.calls) > 10_000:  # forget idle clients
                for k in [k for k, q in self.calls.items() if not q or now - q[-1] > self.window]:
                    del self.calls[k]
            q = self.calls[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.n:
                return self.window - (now - q[0])
            q.append(now)
            return 0


ASK_LIMIT = RateLimit(os.environ.get("RAG_ASK_LIMIT", "20/3600" if PUBLIC else "0"))
SEARCH_LIMIT = RateLimit(os.environ.get("RAG_SEARCH_LIMIT", "200/3600" if PUBLIC else "0"))


class DailyCap:
    """At most `n` answers per UTC day for the whole site (all clients); n=0 =
    no cap. With a hosted model every answer costs tokens (~$0.005 on OVH,
    DEVLOG §105), so this bounds the daily bill whatever the per-IP limits let
    through."""

    def __init__(self, n, clock=time.time):
        self.n, self.clock = int(n), clock
        self.day, self.count = None, 0
        self.lock = threading.Lock()

    def wait(self):
        """0 if one more answer is allowed today (and counts it), else seconds
        until the next UTC day."""
        if not self.n:
            return 0
        now = self.clock()
        with self.lock:
            day = int(now // 86400)
            if day != self.day:
                self.day, self.count = day, 0
            if self.count >= self.n:
                return (day + 1) * 86400 - now
            self.count += 1
            return 0


DAILY_CAP = DailyCap(os.environ.get("RAG_DAILY_ANSWERS", "500" if PUBLIC else "0"))


def client_ip(request):
    return request.client.host if request.client else "?"


def security(event, request=None, **fields):
    """A refusal or anomaly in the security stream; the client only as a salted hash."""
    obs.emit("security", event, **({"client": obs.ip_hash(client_ip(request))} if request is not None else {}),
             **({"route": request.url.path} if request is not None else {}), **fields)


def limit(rate, request, what):
    wait = rate.wait(client_ip(request))
    if wait:
        security("rate_limited", request, what=what, retry_after_s=int(wait) + 1)
        raise HTTPException(429, f"too many {what}; try again in {wait / 60:.0f} min" if wait >= 90
                            else f"too many {what}; try again in {wait:.0f} s",
                            headers={"Retry-After": str(int(wait) + 1)})


def limit_answers(request):
    """The per-IP question limit, then the site's daily answer cap."""
    limit(ASK_LIMIT, request, "questions")
    wait = DAILY_CAP.wait()
    if wait:
        log.warning("daily answer cap reached (RAG_DAILY_ANSWERS)")
        security("daily_cap", request, retry_after_s=int(wait) + 1)
        raise HTTPException(503, f"the site's daily question limit is reached; try again in {wait / 3600:.0f} h"
                            if wait >= 5400 else "the site's daily question limit is reached; try again shortly",
                            headers={"Retry-After": str(int(wait) + 1)})


_waiting = 0
_waiting_lock = threading.Lock()


def take_slot():
    """Wait for a free answer slot (GENERATING), or raise 503: at once if
    MAX_QUEUE requests are already waiting, else after QUEUE_WAIT seconds."""
    global _waiting
    busy = HTTPException(503, f"busy: {MAX_PARALLEL} answer(s) being written; try again shortly",
                         headers={"Retry-After": "30"})
    with _waiting_lock:
        if _waiting >= MAX_QUEUE:
            security("queue_full", waiting=_waiting)
            raise busy
        _waiting += 1
    try:
        got = GENERATING.acquire(timeout=QUEUE_WAIT)
    finally:
        with _waiting_lock:
            _waiting -= 1
    if not got:
        security("queue_timeout", wait_s=QUEUE_WAIT)
        raise busy


class Cancelled(Exception):
    """The client of a streamed answer went away."""


def model_error(e):
    """What a client is told about a model server error (details only when not public)."""
    log.warning(f"model server: {explain(e) or e}")
    security("model_error", error=type(e).__name__)
    return "the model server is unavailable; try again later" if PUBLIC else (explain(e) or str(e))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["How do I summon the Eye of Cthulhu?"])
    k: int = Field(8, ge=1, le=20, description="wiki chunks given to the model")
    think: bool | None = Field(None, description="reasoning on/off; None = default (on, off for fast lookups)")
    history: bool | None = Field(None, description="include History (changelog) chunks; None = decide from the question")
    mode: Literal["hybrid", "vector", "bm25"] = Field("hybrid", description="search: hybrid (default), dense-only or keyword-only")
    agent: bool = Field(True, description="the model searches the local index for what is missing (agent.py); "
                                          "false = one search with the question (faster)")
    followups: bool = Field(True, description="suggest up to 3 next questions after the answer (one short extra "
                                              "model call; not for 'not found' answers)")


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
    followups: list[str] = Field([], description="suggested next questions (streamed: empty here, sent in a "
                                                 "'followups' event after 'done')")
    request_id: str | None = Field(None, description="this answer's id in the logs; POST /v1/feedback with it")
    license: str = LICENSE


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{16}$", description="the answer's request_id")
    rating: Literal["up", "down"]
    reason: Literal["wrong", "incomplete", "no_sources", "other"] | None = None


class TreeResponse(BaseModel):
    item: str
    tree: dict = Field(description='{"item", "amount", "station", "alternatives", "children"} down to raw materials')
    raw_materials: dict[str, int]


state: dict[str, Any] = {}


def load():
    """Searcher, FactBook and model client; tests put fakes into `state` first."""
    if "searcher" not in state:
        from .facts import open_factbook
        from .search import Searcher
        state["searcher"] = Searcher()
        state["book"] = open_factbook(True)
        state["client"] = make_client()
        try:
            state["recipes"] = load_recipes()
            state["drops"] = load_obtained()
            state["shops"] = load_shops()
        except FileNotFoundError:  # an index without facts.json: no crafting trees
            state["recipes"] = state["drops"] = state["shops"] = None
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
    first: dict[str, Any] = {}
    for s, e, item in finder.mentions(answer_text):
        first.setdefault(item, ItemMention(item=item, start=s, end=e))
    items = list(first.values())  # dicts keep insertion order: by first mention
    named = [m.item for m in items]
    focus = [r["id"].split(":", 2)[2] for r in results if r["id"].startswith("facts:recipe:")]
    if CRAFTING_QUESTION.search(question):
        focus += [i for i in finder.named(question, ignore_case=True) if i in named]
    return items, [i for i in dict.fromkeys(focus) if i in finder.items]


def mcp_limit(request):
    """An MCP tool call counts as a /v1/search: None if allowed, else why not."""
    if request is None:
        return None
    wait = SEARCH_LIMIT.wait(client_ip(request))
    if not wait:
        return None
    security("rate_limited", request, what="mcp tool calls", retry_after_s=int(wait) + 1)
    return (f"too many searches; try again in {wait / 60:.0f} min" if wait >= 90
            else f"too many searches; try again in {wait:.0f} s")


MCP = Endpoint(build_server(load, mcp_limit, PUBLIC), PUBLIC)


@asynccontextmanager
async def lifespan(app):
    directory = obs.setup()
    load()
    if directory:
        log.info(f"structured logs in {directory}")
        obs.emit("app", "startup", public=PUBLIC, max_parallel=MAX_PARALLEL, daily_cap=DAILY_CAP.n,
                 questions_logged=obs.enabled("questions"))
    async with MCP.start():
        yield


# online: no /docs, /redoc or /openapi.json (DEVLOG §93)
_DOCS_OFF: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None} if PUBLIC else {}
app = FastAPI(title="terraria-rag", version="1.0",
              description="Answers Terraria questions from the Terraria Wiki with a local model, with citations.",
              lifespan=lifespan, **_DOCS_OFF)


def _sha256(text):
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


# The web app is all files from this server; nothing inline, nothing remote
# (Vite inlines the smallest font files as data: URLs).
CSP = ("default-src 'self'; img-src 'self' data:; font-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; "
       "frame-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'self'")
# The tree page (trees.as_html) has one inline <style> and <script>: allowed by hash only.
TREE_CSP = (f"default-src 'none'; img-src 'self' data:; style-src {_sha256(trees.CSS)}; "
            f"script-src {_sha256(trees.SCRIPT)}; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")


class SecurityHeaders:
    """Security headers on every response (pure ASGI, so streaming and
    disconnects pass through untouched); a response's own CSP wins. /docs
    loads Swagger UI from a CDN, so it gets no CSP."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        docs = scope["path"].startswith(("/docs", "/redoc"))

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                h.setdefault("X-Content-Type-Options", "nosniff")
                h.setdefault("Referrer-Policy", "no-referrer")
                h.setdefault("X-Frame-Options", "SAMEORIGIN")
                if not docs:
                    h.setdefault("Content-Security-Policy", CSP)
            await send(message)
        await self.app(scope, receive, send_with_headers)


app.add_middleware(SecurityHeaders)


class RequestLog:
    """A request id for every request (contextvar, X-Request-ID header) and
    one "http" metrics event per /v1 request with its status and duration
    (pure ASGI: for a streamed answer the duration runs to the stream's end)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid, started, status = obs.new_request_id(), time.monotonic(), {"code": None}

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            if scope["path"].startswith(("/v1/", "/mcp")):
                route = scope["path"] if not scope["path"].startswith("/v1/tree/") else "/v1/tree/{item}"
                obs.emit("metrics", "http", method=scope["method"], route=route, status=status["code"],
                         duration_s=round(time.monotonic() - started, 3))


app.add_middleware(RequestLog)  # outermost: the id is set before anything else runs


def _source(n, r, cited=False):
    return Source(n=n, title=r["title"], section=r["sections"][-1], url=r["url"], kind=r["kind"], cited=cited)


def answer(req, emit=lambda event, data: None, cancelled=None, keep=None):
    """The /v1/ask answer. emit(event, data) is called as it is made: "search"
    for each agent search after the first, "sources" before the model writes,
    "reasoning" and "answer" with text as it comes (used by /v1/ask/stream);
    it may raise Cancelled to stop the answer. `cancelled` (an Event): don't
    start if it is set once a slot is free. `keep` (a dict) gets the sources
    as "results", for followups_for.
    Raises HTTPException (404 nothing found, 503 busy or model server down)."""
    s = load()
    started = time.time()
    clock = time.monotonic()
    # One local GPU: answers beyond MAX_PARALLEL wait for a slot, and past
    # QUEUE_WAIT get a 503 instead of timing out on the model server (§68).
    # The slot covers the agent's searches too: planning them uses the model.
    take_slot()
    queue_wait = time.monotonic() - clock
    searches: list[str] = []
    steps: list[dict[str, Any]] = []
    first_token: dict[str, float] = {}

    def on_search(query, found):
        searches.append(query)
        steps.append(_step(found, time.monotonic() - clock))
        if len(searches) > 1:  # the first search is the question itself
            emit("search", {"query": query, "pages": list(dict.fromkeys(r["title"] for r in found))})

    def on_answer(text):
        first_token.setdefault("s", time.monotonic() - clock)
        emit("answer", {"text": text})
    try:
        if cancelled is not None and cancelled.is_set():
            raise Cancelled
        agent = None
        if req.agent:
            agent = {"client": s["client"], "planner": pick_model(s["client"], think=False), "on_search": on_search}
        results, lookup = prepare(req.question, s["searcher"], s["book"], k=req.k, mode=req.mode,
                                  history=req.history, think=req.think, agent=agent)
        if not steps:  # one search, no agent
            steps.append(_step(results, time.monotonic() - clock))
        if not results:
            raise HTTPException(404, "no matching wiki excerpts found")
        emit("sources", {"lookup": lookup, "sources": [_source(n, r).model_dump() for n, r in enumerate(results, 1)]})
        think = False if lookup else req.think
        model = pick_model(s["client"], think=think)
        out = generate(s["client"], model, build_messages(req.question, results, lookup), think,
                       on_reasoning=lambda text: emit("reasoning", {"text": text}), on_answer=on_answer)
    except openai.OpenAIError as e:
        raise HTTPException(503, model_error(e)) from e
    finally:
        GENERATING.release()
    if keep is not None:
        keep["results"] = results
    sig = answer_signals(req.question, results, out["answer"])
    # Metadata only (F.28): ids, scores and counts; the question and the
    # agent's queries (derived from it) only in the opt-in questions stream.
    obs.emit("metrics", "answer", **{
        "gen_ai.request.model": model, "agent": req.agent, "think": think, "lookup": lookup, "mode": req.mode,
        "k": req.k, "steps": steps, "sources": len(results), "status": sig["status"],
        "citation_coverage": sig["citation_coverage"], "cited": len(sig["cited"]),
        "fact_sources": sig["fact_sources"], "answer_chars": len(out["answer"]), "cut_off": out["cut_off"],
        "budget_forced": out["budget_forced"], "retried_without_reasoning": out.get("retried_without_reasoning", False),
        "queue_wait_s": round(queue_wait, 3), "first_token_s": round(first_token["s"], 3) if first_token else None,
        "duration_s": round(time.monotonic() - clock, 3)})
    obs.emit("questions", "question", question=req.question, searches=searches[1:], status=sig["status"])
    return AskResponse(
        question=req.question, answer=out["answer"], status=sig["status"],
        signals=Signals(**{k: v for k, v in sig.items() if k != "status"}),
        sources=[_source(n, r, n in sig["cited"]) for n, r in enumerate(results, 1)],
        closest_pages=[Page(**p) for p in closest_pages(results)] if sig["status"] == "not_found" else [],
        lookup=lookup, searches=searches[1:], model=model, seconds=round(time.time() - started, 1),
        budget_forced=out["budget_forced"], cut_off=out["cut_off"], request_id=obs.request_id.get(),
        **dict(zip(("items", "crafting_trees"), tree_links(req.question, results, out["answer"], item_finder(s)),
                   strict=True)))


def _step(found, at):
    """One retrieval step for the metrics: what came back, not what was asked."""
    return {"at_s": round(at, 3), "chunks": [r["id"] for r in found],
            "scores": [round(r["score"], 4) if isinstance(r.get("score"), (int, float)) else None for r in found],
            "facts": sum(1 for r in found if r.get("kind") == "facts"), "empty": not found}


def followups_for(req, response, kept):
    """Suggested next questions for an answer (followups.py), [] when not
    wanted, for "not found" answers, or on any model problem."""
    if not req.followups or response.status == "not_found" or not kept.get("results"):
        return []
    s = load()
    try:
        model = pick_model(s["client"], think=False)
    except openai.OpenAIError:
        return []
    if "crafted" not in s:
        s["crafted"] = crafted_names(s["recipes"]) if s.get("recipes") else None
    return suggest_followups(s["client"], model, req.question, response.answer, kept["results"], s["crafted"])


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request):
    limit_answers(request)
    kept: dict[str, Any] = {}
    response = answer(req, keep=kept)
    response.followups = followups_for(req, response, kept)
    return response


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/v1/ask/stream")
def ask_stream(req: AskRequest, request: Request):
    """The /v1/ask answer as Server-Sent Events while it is written (see the
    module docstring). The answer runs in a worker thread, which stops at its
    next event once the client has gone (closing the model server's stream)."""
    limit_answers(request)
    events: queue.Queue = queue.Queue()
    cancelled = threading.Event()

    def emit(event, data):
        if cancelled.is_set():
            raise Cancelled
        events.put((event, data))

    def work():
        started = time.monotonic()
        try:
            kept: dict[str, Any] = {}
            response = answer(req, emit, cancelled, keep=kept)
            events.put(("done", response.model_dump()))
            # after "done", so the answer never waits for the suggestions
            if not cancelled.is_set():
                events.put(("followups", {"questions": followups_for(req, response, kept)}))
        except Cancelled:
            log.info("client went away: answer stopped")
            obs.emit("metrics", "answer_cancelled", after_s=round(time.monotonic() - started, 3))
        except HTTPException as e:
            events.put(("error", {"status": e.status_code, "detail": e.detail}))
            obs.emit("metrics", "answer_error", status=e.status_code)
        except Exception as e:  # noqa: BLE001  (report it to the client instead of hanging the stream)
            log.exception("answer failed")
            security("internal_error", request, error=type(e).__name__)
            events.put(("error", {"status": 500, "detail": "internal error" if PUBLIC else str(e)}))
        events.put(None)
    # the worker inherits the request's context (its request id)
    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()

    async def stream():
        try:
            while (item := await run_in_threadpool(events.get)) is not None:
                yield _sse(*item)
        finally:  # done, or the client disconnected
            cancelled.set()
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/v1/feedback")
def feedback(req: FeedbackRequest, request: Request):
    """Thumbs up/down on an answer, by its request_id (metrics stream; no
    free text, so no personal data)."""
    limit(SEARCH_LIMIT, request, "requests")
    obs.emit("metrics", "feedback", answer_request_id=req.request_id, rating=req.rating, reason=req.reason)
    return {"ok": True}


@app.post("/v1/search", response_model=SearchResponse)
def search(req: SearchRequest, request: Request):
    """The sources /v1/ask would give the model, without asking it: cheap, for
    comparing search modes (the web app's hybrid vs dense-only view)."""
    limit(SEARCH_LIMIT, request, "searches")
    s = load()
    results, lookup = prepare(req.question, s["searcher"], s["book"], k=req.k, mode=req.mode, history=req.history)
    return SearchResponse(question=req.question, mode=req.mode, lookup=lookup,
                          sources=[_source(n, r) for n, r in enumerate(results, 1)])


@app.get("/v1/tree/{item:path}", response_model=TreeResponse)
def tree(item: str, amount: int = Query(1, ge=1, le=9999), depth: int = Query(MAX_DEPTH, ge=1, le=MAX_DEPTH),
         format: Literal["json", "html"] = "json", embed: bool = False):
    """An item's crafting tree from the wiki's recipe tables (trees.py), down to
    raw materials; format=html is the drawn page the web app's tree tab shows."""
    s = load()
    recipes = s.get("recipes")
    if not recipes:
        raise HTTPException(404, "no recipe data in this index (facts.json)")
    name = find_item(item, recipes)
    if not crafting_recipes(name, recipes):
        raise HTTPException(404, f"no crafting recipe for {item!r}")
    if format == "html":
        return HTMLResponse(as_html(name, recipes, amount, depth, embed=embed, drops=s.get("drops"), shops=s.get("shops")), headers={"Content-Security-Policy": TREE_CSP})
    node = build(name, recipes, amount, depth)
    return TreeResponse(item=name, tree=node, raw_materials=raw_materials(node))


@app.get("/v1/items", response_model=list[str])
def items():
    """Every item with a crafting tree (GET /v1/tree/{item}), sorted by name."""
    s = load()
    if not s.get("recipes"):
        return []
    if "craftable" not in s:
        s["craftable"] = sorted((k for k in s["recipes"] if crafting_recipes(k, s["recipes"])), key=str.lower)
    return s["craftable"]


def page_list(s):
    """The indexed pages ({"title", "url", "chunks"}, by title), read once."""
    if "pages" not in s:
        got = s["searcher"].collection.get(include=["metadatas"])
        pages: dict[str, Any] = {}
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
    if PUBLIC:  # no addresses or model lists online
        return {"status": "ok" if model_server["ok"] else "degraded", "model_server": {"ok": model_server["ok"]},
                "index": {"chunks": s["searcher"].collection.count()}}
    return {"status": "ok" if model_server["ok"] else "degraded",
            "index": {"build": meta.get("build"), "embedding_model": meta.get("model"),
                      "chunks": s["searcher"].collection.count()},
            "model_server": model_server}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request):
    """Prometheus counters (metrics.py, DEVLOG §111) for monitoring inside the
    hosting network: OVH AI Deploy scrapes /metrics on the container itself.
    A request that came through a public proxy (it carries X-Forwarded-For:
    OVH's gateway, Caddy) gets a 404, so visitors can't read traffic and cost."""
    if "x-forwarded-for" in request.headers:
        raise HTTPException(404, "Not Found")
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


class _QuietMetrics(logging.Filter):
    """Keep the scraper's /metrics requests (twice a second on AI Deploy) out of
    uvicorn's access log."""

    def filter(self, record):
        args = record.args if isinstance(record.args, tuple) else ()
        return not (len(args) >= 3 and str(args[2]).startswith("/metrics"))


logging.getLogger("uvicorn.access").addFilter(_QuietMetrics())


# MCP (mcp_server.py) before the mounts, so the web app's "/" doesn't catch it.
app.router.routes.append(Route("/mcp", MCP))

# Item sprites for the tree pages (sprites.py saves them with the index).
if SPRITES_DIR.is_dir():
    app.mount("/sprites", StaticFiles(directory=SPRITES_DIR), name="sprites")
# The web app last, so the /v1 routes and /docs come first. Only when built.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
