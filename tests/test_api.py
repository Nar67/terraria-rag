import threading
from types import SimpleNamespace

import openai
import pytest
from fastapi.testclient import TestClient

from terraria_rag import api

RESULTS = [
    {"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "url": "https://w/King_Slime",
     "sections": ["King Slime", "King Slime: drops (from the wiki)"], "text": "King Slime > drops"},
    {"id": "King Slime#1", "kind": "content", "title": "King Slime", "url": "https://w/King_Slime",
     "sections": ["King Slime > Tips"], "text": "King Slime > Tips\nUse platforms."},
    {"id": "Slime#1", "kind": "content", "title": "Slime", "url": "https://w/Slime",
     "sections": ["Slime"], "text": "Slime\nSlimes are enemies."},
]


@pytest.fixture
def client(monkeypatch):
    collection = SimpleNamespace(
        get=lambda include, where=None: (
            {"documents": ["Item IDs > ID list\n1 | Zenith Statue | ZS\n"]} if where else
            {"metadatas": [{"title": "King Slime", "url": "https://w/King_Slime"},
                           {"title": "King Slime", "url": "https://w/King_Slime"},
                           {"title": "Slime", "url": "https://w/Slime"}]}),
        metadata={"build": "b1", "model": "bge"}, count=lambda: 3)
    models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="m")]))
    monkeypatch.setattr(api, "state", {"searcher": SimpleNamespace(collection=collection), "book": None,
                                       "client": SimpleNamespace(models=models)})
    calls = []
    monkeypatch.setattr(api, "prepare", lambda q, searcher, book, **kw: calls.append(kw) or (RESULTS, True))
    api.prepare_calls = calls
    monkeypatch.setattr(api, "pick_model", lambda client, think=None: "qwen-test")
    return TestClient(api.app)


def answer_with(monkeypatch, text):
    def generate(client, model, messages, think, on_reasoning=lambda t: None, on_answer=lambda t: None):
        on_reasoning("thinking...")
        for word in text.split(" "):  # streamed word by word, like the real one
            on_answer(word + " ")
        return {"answer": text, "budget_forced": False, "cut_off": False}
    monkeypatch.setattr(api, "generate", generate)


def test_ask_answered(client, monkeypatch):
    answer_with(monkeypatch, "King Slime drops the Royal Gel in Expert Mode [1].\nUse platforms to dodge it [2].")
    r = client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["lookup"] is True and body["model"] == "qwen-test"
    assert [s["cited"] for s in body["sources"]] == [True, True, False]
    assert body["signals"] == {"title_named": True, "fact_sources": ["drops"], "citation_coverage": 1.0, "cited": [1, 2]}
    assert body["closest_pages"] == [] and "CC BY-NC-SA" in body["license"]


def test_ask_not_found_lists_closest_pages(client, monkeypatch):
    answer_with(monkeypatch, "The provided wiki excerpts don't cover the Crystal Dragon.")
    body = client.post("/v1/ask", json={"question": "How do I summon the Crystal Dragon?"}).json()
    assert body["status"] == "not_found"
    assert body["closest_pages"] == [{"title": "King Slime", "url": "https://w/King_Slime"},
                                     {"title": "Slime", "url": "https://w/Slime"}]


def test_ask_validates_and_reports_a_down_model_server(client, monkeypatch):
    assert client.post("/v1/ask", json={"question": "?"}).status_code == 422   # too short

    def down(*a, **kw):
        raise openai.APIConnectionError(request=None)
    monkeypatch.setattr(api, "generate", down)
    r = client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert r.status_code == 503


def test_documents_and_health(client):
    docs = client.get("/v1/documents", params={"q": "slime", "limit": 1}).json()
    assert docs["total"] == 2 and docs["pages"] == [{"title": "King Slime", "url": "https://w/King_Slime", "chunks": 2}]
    health = client.get("/v1/health").json()
    assert health["status"] == "ok" and health["index"] == {"build": "b1", "embedding_model": "bge", "chunks": 3}


def test_search_returns_sources_in_the_requested_mode(client):
    r = client.post("/v1/search", json={"question": "What does King Slime drop?", "mode": "vector", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "vector" and [s["title"] for s in body["sources"]] == ["King Slime", "King Slime", "Slime"]
    assert api.prepare_calls[-1]["mode"] == "vector" and api.prepare_calls[-1]["k"] == 5
    assert client.post("/v1/search", json={"question": "x y z", "mode": "magic"}).status_code == 422


def test_ask_is_busy_when_every_slot_is_taken(client, monkeypatch):
    """One local GPU: a request that can't get a slot in time gets a 503 with
    Retry-After instead of piling up on the model server (§68); slots are
    given back after errors too."""
    import threading
    answer_with(monkeypatch, "King Slime drops Gel [1].")
    monkeypatch.setattr(api, "GENERATING", threading.BoundedSemaphore(1))
    monkeypatch.setattr(api, "QUEUE_WAIT", 0.01)
    api.GENERATING.acquire()  # another answer is being written
    r = client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert r.status_code == 503 and r.headers["retry-after"] == "30"
    api.GENERATING.release()

    def down(*a, **kw):
        raise openai.APIConnectionError(request=None)
    monkeypatch.setattr(api, "generate", down)
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 503
    answer_with(monkeypatch, "King Slime drops Gel [1].")
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 200


def test_ask_uses_agent_mode_by_default_and_reports_its_searches(client, monkeypatch):
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")

    def prepare(q, searcher, book, agent=None, **kw):
        api.prepare_calls.append({"agent": agent, **kw})
        if agent:
            for query in (q, "Royal Gel"):  # the first search, then one of the agent's own
                agent["on_search"](query, [])
        return RESULTS, True
    monkeypatch.setattr(api, "prepare", prepare)
    body = client.post("/v1/ask", json={"question": "What does King Slime drop?"}).json()
    assert api.prepare_calls[-1]["agent"]["planner"] == "qwen-test"
    assert body["searches"] == ["Royal Gel"]
    body = client.post("/v1/ask", json={"question": "What does King Slime drop?", "agent": False}).json()
    assert api.prepare_calls[-1]["agent"] is None and body["searches"] == []



def sse_events(response):
    """[(event, data)] from a text/event-stream body."""
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], __import__("json").loads(lines["data"])))
    return out


def test_ask_stream_sends_searches_sources_text_then_the_same_answer(client, monkeypatch):
    text = "King Slime drops the Royal Gel [1]."
    answer_with(monkeypatch, text)

    def prepare(q, searcher, book, agent=None, **kw):
        for query in (q, "Royal Gel"):
            agent["on_search"](query, RESULTS[:1])
        return RESULTS, False
    monkeypatch.setattr(api, "prepare", prepare)
    r = client.post("/v1/ask/stream", json={"question": "What does King Slime drop?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r)
    kinds = [e for e, _ in events]
    assert kinds[:3] == ["search", "sources", "reasoning"] and kinds[-2:] == ["done", "followups"]
    assert events[0][1] == {"query": "Royal Gel", "pages": ["King Slime"]}
    assert "".join(d["text"] for e, d in events if e == "answer").strip() == text
    done = events[-2][1]
    assert done == client.post("/v1/ask", json={"question": "What does King Slime drop?"}).json() | {
        "seconds": done["seconds"], "request_id": done["request_id"]}
    assert done["request_id"] == r.headers["X-Request-ID"]  # the worker thread kept the request's id


def test_followups_come_in_the_json_and_after_done_in_the_stream(client, monkeypatch):
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    calls = []

    def suggest(client_, model, question, answer, results, crafted=None):
        calls.append((model, question, answer, len(results)))
        return ["Where do I find King Slime?"]
    monkeypatch.setattr(api, "suggest_followups", suggest)
    body = client.post("/v1/ask", json={"question": "What does King Slime drop?"}).json()
    assert body["followups"] == ["Where do I find King Slime?"]
    assert calls[-1] == ("qwen-test", "What does King Slime drop?", "King Slime drops the Royal Gel [1].", 3)
    events = sse_events(client.post("/v1/ask/stream", json={"question": "What does King Slime drop?"}))
    assert events[-2][0] == "done" and events[-2][1]["followups"] == []
    assert events[-1] == ("followups", {"questions": ["Where do I find King Slime?"]})
    # not wanted, or a "not found" answer: no extra model call
    n = len(calls)
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?", "followups": False}).json()["followups"] == []
    answer_with(monkeypatch, "The provided wiki excerpts don't cover the Crystal Dragon.")
    events = sse_events(client.post("/v1/ask/stream", json={"question": "How do I summon the Crystal Dragon?"}))
    assert events[-1] == ("followups", {"questions": []}) and len(calls) == n


def test_ask_stream_reports_errors_as_events(client, monkeypatch):
    monkeypatch.setattr(api, "prepare", lambda q, searcher, book, **kw: ([], False))
    events = sse_events(client.post("/v1/ask/stream", json={"question": "What does King Slime drop?"}))
    assert events == [("error", {"status": 404, "detail": "no matching wiki excerpts found"})]


def recipe(result, ingredients):
    return {"result": result, "amount": "1", "station": "Anvil", "versions": None, "page": result.replace(" ", "_"),
            "ingredients": [{"item": i, "amount": str(n)} for i, n in ingredients]}


RECIPES = {"Zenith": [recipe("Zenith", [("Terra Blade", 1), ("Meowmere", 1)])],
           "Terra Blade": [recipe("Terra Blade", [("Broken Hero Sword", 1)])]}


def test_ask_names_the_items_with_a_crafting_tree(client, monkeypatch):
    api.state["recipes"] = RECIPES
    api.state.pop("finder", None)
    answer_with(monkeypatch, "The Zenith needs a Terra Blade and a Meowmere [2], not a Zenith Statue; Zenith.")
    body = client.post("/v1/ask", json={"question": "how do i craft the zenith?"}).json()
    assert body["items"] == [{"item": "Zenith", "start": 4, "end": 10},       # Meowmere: no recipe
                             {"item": "Terra Blade", "start": 19, "end": 30}]
    assert body["crafting_trees"] == ["Zenith"]
    body = client.post("/v1/ask", json={"question": "Is the zenith worth it?"}).json()
    assert body["crafting_trees"] == []                    # not a crafting question
    api.state.update(recipes=None, finder=None)
    assert client.post("/v1/ask", json={"question": "how do i craft the zenith?"}).json()["items"] == []


def test_tree_endpoint(client):
    api.state["recipes"] = RECIPES
    api.state.pop("finder", None)
    body = client.get("/v1/tree/zenith", params={"amount": 2}).json()
    assert body["item"] == "Zenith" and body["raw_materials"] == {"Broken Hero Sword": 2, "Meowmere": 2}
    assert body["tree"]["children"][0]["item"] == "Terra Blade"
    page = client.get("/v1/tree/Zenith", params={"format": "html"})
    assert page.headers["content-type"].startswith("text/html") and "Zenith" in page.text
    assert client.get("/v1/tree/Meowmere").status_code == 404


def test_items_lists_the_craftable_items(client):
    assert client.get("/v1/items").json() == []           # no recipe data
    api.state["recipes"] = RECIPES
    assert client.get("/v1/items").json() == ["Terra Blade", "Zenith"]   # Meowmere has no recipe


def test_rate_limit_counts_per_key_and_window():
    now = [0.0]
    rate = api.RateLimit("2/60", clock=lambda: now[0])
    assert rate.wait("a") == 0 and rate.wait("a") == 0
    assert rate.wait("a") == 60 and rate.wait("b") == 0   # a is out, b has its own budget
    now[0] = 30
    assert rate.wait("a") == 30
    now[0] = 60
    assert rate.wait("a") == 0                             # the first call left the window
    assert api.RateLimit("0").wait("a") == 0               # 0 = off


def test_ask_over_the_limit_is_429(client, monkeypatch):
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    monkeypatch.setattr(api, "ASK_LIMIT", api.RateLimit("1/3600"))
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 200
    r = client.post("/v1/ask/stream", json={"question": "What does King Slime drop?"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 3500 and "60 min" in r.json()["detail"]


def test_daily_cap_counts_per_utc_day():
    now = [86400 * 100 + 3600.0]  # 01:00 UTC
    cap = api.DailyCap("2", clock=lambda: now[0])
    assert cap.wait() == 0 and cap.wait() == 0
    assert cap.wait() == 23 * 3600                        # until midnight UTC
    now[0] = 86400 * 101 + 1                              # the next day: a fresh count
    assert cap.wait() == 0
    assert api.DailyCap("0").wait() == 0                  # 0 = off


def test_ask_over_the_daily_cap_is_503(client, monkeypatch):
    """The cap is for the whole site: a second client is refused too."""
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    monkeypatch.setattr(api, "DAILY_CAP", api.DailyCap("1"))
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 200
    r = client.post("/v1/ask/stream", json={"question": "What does King Slime drop?"},
                    headers={"X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 503 and "daily question limit" in r.json()["detail"]
    assert int(r.headers["Retry-After"]) > 0


def test_full_queue_is_503_at_once(client, monkeypatch):
    answer_with(monkeypatch, "x")
    monkeypatch.setattr(api, "MAX_QUEUE", 0)
    r = client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "30"


def test_answer_stops_when_its_client_is_gone(client, monkeypatch):
    answer_with(monkeypatch, "one two three")
    cancelled = threading.Event()
    seen = []

    def emit(event, data):
        seen.append(event)
        if event == "reasoning":  # the client goes away while the model thinks
            cancelled.set()
            raise api.Cancelled

    with pytest.raises(api.Cancelled):
        api.answer(api.AskRequest(question="What does King Slime drop?", agent=False), emit, cancelled)
    assert seen == ["sources", "reasoning"]
    assert api.GENERATING.acquire(timeout=0)  # the slot was given back
    api.GENERATING.release()
    with pytest.raises(api.Cancelled):        # gone before a slot was free: doesn't start
        api.answer(api.AskRequest(question="What does King Slime drop?"), cancelled=cancelled)


def test_security_headers(client):
    h = client.get("/v1/health").headers
    assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "SAMEORIGIN"
    assert "default-src 'self'" in h["Content-Security-Policy"] and "frame-ancestors 'self'" in h["Content-Security-Policy"]
    assert "font-src 'self' data:" in h["Content-Security-Policy"]  # Vite inlines small fonts
    api.state["recipes"] = RECIPES
    tree = client.get("/v1/tree/Zenith", params={"format": "html"}).headers["Content-Security-Policy"]
    assert tree == api.TREE_CSP and "script-src 'sha256-" in tree   # the page's inline script, by hash only


def test_public_mode_hides_internals(client, monkeypatch):
    monkeypatch.setattr(api, "PUBLIC", True)
    body = client.get("/v1/health").json()
    assert body == {"status": "ok", "model_server": {"ok": True}, "index": {"chunks": 3}}

    def broken(*a, **kw):
        raise openai.APIConnectionError(request=None)
    monkeypatch.setattr(api, "generate", broken)
    r = client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert r.status_code == 503 and r.json()["detail"] == "the model server is unavailable; try again later"
