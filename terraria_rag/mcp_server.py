"""The wiki index as MCP tools, for any model (DEVLOG §118).

Served by the API at /mcp (streamable HTTP, stateless, JSON responses), so
an MCP client (Claude, Cursor, an agent framework) can use this project's
retrieval with its own model: `search_wiki` is the hybrid search the answers
use (with the fact sources a question clearly asks for), the other tools are
the exact infobox lookups of agent mode (facts.py) and the crafting trees
(trees.py). No tool calls a language model, so a tool call costs only the
search: the client's model writes the answer.

Stateless on purpose: the online app scales to zero and restarts, which
would drop server-side sessions. Each tool call counts against the same
per-IP limit as /v1/search (RAG_SEARCH_LIMIT) and is logged as one
"mcp_tool" metrics event (tool, duration, result size, hit or miss).

Online (RAG_PUBLIC) a request with an Origin header is refused (403, as the
spec requires for an invalid Origin) unless the origin is listed in
RAG_MCP_ORIGINS (comma-separated); clients outside a browser send none.
"""
import difflib
import functools
import os
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.responses import PlainTextResponse, Response

from . import obs
from .download import page_url
from .pipeline import retrieve
from .trees import build, crafting_recipes, find_item, raw_materials

INSTRUCTIONS = """Search and exact data from the Terraria Wiki (terraria.wiki.gg), from a local index of the wiki.

Use search_wiki for any Terraria question; for drops, stats, recipes, spawn conditions, boss progression and boss lists, the lookup tools give exact infobox data, more reliable than reading tables. Look things up by their wiki page name ("King Slime", "Night's Edge").

Answer from what the tools return and cite the wiki URL each excerpt comes with. Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0."""

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
Name = Annotated[str, Field(min_length=1, max_length=100, description='exact wiki page name, e.g. "King Slime"')]
Mode = Annotated[Literal["classic", "expert", "master"] | None,
                 Field(description="only this difficulty (leave out for all)")]
MAX_EXCERPT = 2500  # characters per excerpt; a few chunks are whole tables


def excerpts(results):
    """Results as numbered excerpts with their URL, as the answer model sees them."""
    if not results:
        return "Nothing found."
    parts = []
    for n, r in enumerate(results, 1):
        kind = f" ({r['kind']})" if r["kind"] in ("history", "facts") else ""
        text = r["text"] if len(r["text"]) <= MAX_EXCERPT else r["text"][:MAX_EXCERPT] + " […]"
        parts.append(f"[{n}]{kind} {r['url']}\n{text}")
    return "\n\n".join(parts) + "\n\nWiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0."


def not_found(kind, name, names):
    joined = {n.replace(" ", "") for n in names if " " in n}  # facts.py's one-word spellings ("kingslime")
    close = difflib.get_close_matches(name.lower(), [n for n in names if n not in joined], n=5, cutoff=0.6)
    hint = f" Close names: {', '.join(close)}." if close else " Check the exact page name, or use search_wiki."
    return f"No {kind} data for {name!r}.{hint}"


MISSES = ("No ", "Nothing found")  # how a tool's text starts when it found nothing


def logged(fn):
    """One "mcp_tool" metrics event per call: tool, duration, result size and
    whether it found anything ("refused" for a tool error, e.g. the limit)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        started, result, text = time.monotonic(), "refused", ""
        try:
            text = fn(*args, **kwargs)
            result = "miss" if text.startswith(MISSES) else "hit"
            return text
        finally:
            obs.emit("metrics", "mcp_tool", tool=fn.__name__, result=result, chars=len(text),
                     duration_s=round(time.monotonic() - started, 3))
    return wrapper


def build_server(load: Callable[[], dict[str, Any]], check_limit: Callable[[Any], str | None],
                 public: bool) -> MCPServer:
    """The MCP server. load(): the API's state (searcher, book, recipes).
    check_limit(request): None if the call is allowed, else the refusal text;
    request is the HTTP request (None outside HTTP)."""
    server = MCPServer("terraria-wiki", title="Terraria Wiki", version="1.0", instructions=INSTRUCTIONS,
                       website_url="https://github.com/Nar67/terraria-rag")

    def allowed(ctx):
        refusal = check_limit(ctx.request_context.request)
        if refusal:
            raise ToolError(refusal)
        return load()

    def fact(ctx, kind, name, mode=None):
        s = allowed(ctx)
        book = s.get("book")
        if book is None:
            raise ToolError("no fact data in this index")
        source = book.lookup(kind, name.strip(), mode)
        return excerpts([source]) if source else not_found(kind, name, getattr(book, "names", []))

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def search_wiki(query: Annotated[str, Field(min_length=3, max_length=500,
                                                description="a question or a short, specific search")],
                    ctx: Context,
                    k: Annotated[int, Field(ge=1, le=20, description="wiki excerpts to return")] = 8) -> str:
        """Hybrid (keyword + semantic) search of the Terraria Wiki. Returns the
        best matching excerpts, each with its wiki URL, plus exact infobox data
        when the query clearly asks for drops, stats or a recipe. Search again
        by page name for anything the excerpts only mention."""
        s = allowed(ctx)
        results, _ = retrieve(query, s["searcher"], s.get("book"), k=k)
        return excerpts(results)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def drops(name: Name, ctx: Context, mode: Mode = None) -> str:
        """Everything an enemy or boss drops, with rates per difficulty, groups
        and Treasure Bag contents."""
        return fact(ctx, "drops", name, mode)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def stats(name: Name, ctx: Context, mode: Mode = None) -> str:
        """Health, damage, defense etc. of an enemy or boss per difficulty, plus
        its type and environment."""
        return fact(ctx, "stats", name, mode)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def recipe(item: Name, ctx: Context) -> str:
        """How an item is crafted: ingredients with amounts and the crafting station."""
        return fact(ctx, "recipe", item)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def spawn_conditions(name: Name, ctx: Context) -> str:
        """What makes an enemy, boss, NPC or event spawn, appear, move in or
        start: biome, layer, time, Hardmode, bosses defeated, special rules."""
        return fact(ctx, "conditions", name)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def progression(boss: Name, ctx: Context) -> str:
        """What defeating a boss unlocks, and which bosses come next (optional
        or on the main path)."""
        return fact(ctx, "progression", boss)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def bosses(ctx: Context, stage: Literal["pre-hardmode", "hardmode", "event", "all"] = "all") -> str:
        """All bosses of a stage in progression order, each marked optional or
        on the main path."""
        return fact(ctx, "bosses", stage)

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @logged
    def crafting_tree(item: Name, ctx: Context,
                      amount: Annotated[int, Field(ge=1, le=9999)] = 1) -> str:
        """An item's full crafting tree down to raw materials: each step with
        its station, and the total raw materials for `amount` of the item."""
        s = allowed(ctx)
        recipes = s.get("recipes")
        if not recipes:
            raise ToolError("no recipe data in this index")
        name = find_item(item.strip(), recipes)
        if not crafting_recipes(name, recipes):
            return not_found("crafting recipe", item, [k.lower() for k in recipes])
        node = build(name, recipes, amount)
        lines: list[str] = []

        def walk(n, depth):
            station = f" at {n['station']}" if n["station"] else ""
            lines.append(f"{'  ' * depth}- {n['item']} ×{n['amount']}{station}")
            for child in n["children"]:
                walk(child, depth + 1)
        walk(node, 0)
        raw = ", ".join(f"{k} ×{v}" for k, v in sorted(raw_materials(node).items()))
        url = page_url(name)
        return (f"Crafting tree for {name} ×{amount} ({url}):\n" + "\n".join(lines)
                + f"\n\nRaw materials in total: {raw}\n\nWiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0.")

    return server


def security_settings(public):
    """Online the Host is the hosting's domain and clients aren't browsers on
    this machine, so the DNS-rebinding check (which only allows localhost)
    is off; locally it stays on."""
    if public:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return TransportSecuritySettings(
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])


FORBIDDEN_ORIGIN = b'{"jsonrpc": "2.0", "error": {"code": -32600, "message": "Origin not allowed"}}'


class Endpoint:
    """The ASGI app at /mcp. A session manager runs only once, so every
    lifespan (the server's, or each test client's) starts a fresh one.
    origins: the browser origins allowed online (default RAG_MCP_ORIGINS)."""

    def __init__(self, server: MCPServer, public: bool, origins: list[str] | None = None):
        self.server, self.public = server, public
        if origins is None:
            origins = [o.strip().rstrip("/") for o in os.environ.get("RAG_MCP_ORIGINS", "").split(",") if o.strip()]
        self.origins = set(origins)
        self.app: Any = None

    def start(self):
        """A new session manager; returns its run() context manager for the lifespan."""
        self.app = self.server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True,
                                                   json_response=True,
                                                   transport_security=security_settings(self.public))
        return self.server.session_manager.run()

    async def __call__(self, scope, receive, send):
        if self.app is None:
            raise RuntimeError("the MCP endpoint runs inside the app's lifespan")
        if scope["method"] != "POST":
            # A GET would open a server-to-client event stream that stays open: no
            # use without sessions, and online it would keep the app from sleeping.
            # The spec lets a server answer it with 405.
            await PlainTextResponse("Method Not Allowed", 405, headers={"Allow": "POST"})(scope, receive, send)
            return
        if self.public:  # locally the SDK's own check allows localhost origins only
            origin = dict(scope["headers"]).get(b"origin")
            if origin is not None and origin.decode("latin-1").rstrip("/") not in self.origins:
                obs.emit("security", "mcp_origin_refused")
                await Response(FORBIDDEN_ORIGIN, 403, media_type="application/json")(scope, receive, send)
                return
        await self.app(scope, receive, send)
