"""The MCP endpoint (mcp_server.py, DEVLOG §118): JSON-RPC over HTTP at /mcp
on the real app, with a fake index."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from terraria_rag import api, mcp_server
from terraria_rag.mcp_server import Endpoint, build_server
from tests.test_trees import RECIPES

HEADERS = {"accept": "application/json, text/event-stream"}
RESULTS = [{"id": "King Slime#1", "kind": "content", "title": "King Slime", "url": "https://w/King_Slime",
            "sections": ["King Slime"], "text": "King Slime > Tips\nUse platforms."}]
DROPS = {"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "url": "https://w/King_Slime",
         "sections": ["King Slime"], "text": "King Slime > drops\n- Expert: Royal Gel 100%"}


def rpc(c, method, params=None, **headers):
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
               headers={**HEADERS, **headers})
    return r


def call(c, tool, **arguments):
    body = rpc(c, "tools/call", {"name": tool, "arguments": arguments}).json()["result"]
    return body["content"][0]["text"], body["isError"]


@pytest.fixture
def client(monkeypatch):
    lookups = []
    book = SimpleNamespace(names=["king slime", "kingslime", "ice slime", "eye of cthulhu"],
                           lookup=lambda kind, name, mode=None: lookups.append((kind, name, mode))
                           or (DROPS if name == "King Slime" else None))
    monkeypatch.setattr(api, "state", {"searcher": SimpleNamespace(), "book": book, "client": None,
                                       "recipes": RECIPES})
    searches = []
    monkeypatch.setattr(mcp_server, "retrieve",
                        lambda q, searcher, book, k: searches.append((q, k)) or (RESULTS, None))
    with TestClient(api.app, base_url="http://localhost") as c:
        c.lookups, c.searches = lookups, searches
        yield c


def test_lists_the_tools_without_the_context_argument(client):
    tools = {t["name"]: t for t in rpc(client, "tools/list").json()["result"]["tools"]}
    assert set(tools) == {"search_wiki", "drops", "stats", "recipe", "spawn_conditions", "progression",
                          "bosses", "crafting_tree"}
    assert set(tools["drops"]["inputSchema"]["properties"]) == {"name", "mode"}
    assert tools["search_wiki"]["annotations"]["readOnlyHint"] is True


def test_search_returns_numbered_excerpts_with_urls_and_the_license(client):
    text, error = call(client, "search_wiki", query="King Slime tips", k=3)
    assert not error and text.startswith("[1] https://w/King_Slime\nKing Slime > Tips")
    assert "CC BY-NC-SA" in text and client.searches == [("King Slime tips", 3)]
    assert call(client, "search_wiki", query="x", k=3)[1] is True  # too short: a tool error


def test_fact_lookups_and_close_names_for_a_miss(client):
    text, _ = call(client, "drops", name="King Slime", mode="expert")
    assert "[1] (facts) https://w/King_Slime" in text and "Royal Gel" in text
    assert client.lookups[-1] == ("drops", "King Slime", "expert")
    text, error = call(client, "drops", name="King Slme")
    assert not error and "No drops data" in text and "king slime" in text and "kingslime" not in text
    call(client, "spawn_conditions", name="Truffle")
    call(client, "bosses")
    assert client.lookups[-2:] == [("conditions", "Truffle", None), ("bosses", "all", None)]


def test_crafting_tree_down_to_raw_materials(client):
    text, _ = call(client, "crafting_tree", item="sword", amount=2)
    assert text.startswith("Crafting tree for Sword ×2")
    assert "- Sword ×2 at Anvil" in text and "Raw materials in total: Gem ×2, Ore ×12" in text
    assert "No crafting recipe data" in call(client, "crafting_tree", item="Ore")[0]


def test_each_tool_call_is_logged(client, monkeypatch):
    events = []
    monkeypatch.setattr(mcp_server.obs, "emit", lambda stream, event, **f: events.append((stream, event, f)))
    call(client, "drops", name="King Slime")
    call(client, "drops", name="Nobody")
    tools = [f for s, e, f in events if e == "mcp_tool"]
    assert [(t["tool"], t["result"]) for t in tools] == [("drops", "hit"), ("drops", "miss")]
    assert tools[0]["chars"] > 0 and tools[0]["duration_s"] >= 0


def test_no_event_stream_on_get(client):
    """A GET would hold a stream open forever (and online keep the app awake)."""
    assert client.get("/mcp", headers={"accept": "text/event-stream"}).status_code == 405


def test_tool_calls_count_against_the_search_limit(client, monkeypatch):
    events = []
    monkeypatch.setattr(mcp_server.obs, "emit", lambda stream, event, **f: events.append((event, f)))
    monkeypatch.setattr(api, "SEARCH_LIMIT", api.RateLimit("1/3600"))
    assert call(client, "drops", name="King Slime")[1] is False
    text, error = call(client, "drops", name="King Slime")
    assert error and "too many searches" in text
    assert [f["result"] for e, f in events if e == "mcp_tool"] == ["hit", "refused"]


def test_origin_check_online():
    """Online: no Origin (any client outside a browser) is fine, a listed one
    too; any other gets 403, as the spec requires."""
    from fastapi import FastAPI
    from starlette.routing import Route

    endpoint = Endpoint(build_server(lambda: {}, lambda request: None, True), True,
                        origins=["https://terraria.example"])
    app = FastAPI(lifespan=lambda app: endpoint.start())
    app.router.routes.append(Route("/mcp", endpoint))
    with TestClient(app, base_url="https://terraria.example") as c:
        assert rpc(c, "tools/list").status_code == 200
        assert rpc(c, "tools/list", origin="https://terraria.example").status_code == 200
        r = rpc(c, "tools/list", origin="https://evil.example")
        assert r.status_code == 403 and r.json()["error"]["message"] == "Origin not allowed"


def test_host_check_locally_but_not_online():
    """Locally only localhost may call it (DNS rebinding); online the Host is
    the hosting's domain."""
    from fastapi import FastAPI
    from starlette.routing import Route

    for public, status in ((False, 421), (True, 200)):
        endpoint = Endpoint(build_server(lambda: {}, lambda request: None, public), public)
        app = FastAPI(lifespan=lambda app, e=endpoint: e.start())
        app.router.routes.append(Route("/mcp", endpoint, methods=["POST"]))
        with TestClient(app, base_url="https://terraria.example") as c:
            assert rpc(c, "tools/list").status_code == status
