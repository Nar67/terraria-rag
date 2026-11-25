"""Streamlit dashboard for terraria-rag; talks to the HTTP API (api.py) (DEVLOG §60).

    uv run uvicorn api:app --host 127.0.0.1 --port 8000      # the API
    uv run --group ui streamlit run dashboard.py              # this page

Ask a question and watch it being answered (POST /v1/ask/stream): the agent's
searches, the model thinking, then the answer word by word. Then the answer
with clickable citations, its status and support signals, the ranked sources
(cited ones marked), the closest pages for a "not found" answer, and
optionally the retrieval of hybrid vs dense-only search side by side
(POST /v1/search: sources only, no model). Items with a crafting tree link
to it (?tree=<item> opens the "Crafting tree" tab on that item), and the
tree of an item the question asks how to make sits under the answer.
"""
import base64
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import httpx

API = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")
# The Zenith sprite from the Terraria Wiki (terraria.wiki.gg/images/Zenith.png).
ICON = Path(__file__).parent / "assets" / "zenith.png"
STATUS = {"answered": ("Answered", "green"), "partial": ("Partly answered", "orange"),
          "not_found": ("Not found in the wiki", "red")}


def link_citations(answer, sources):
    """'[3]' -> '[[3]](url)': each citation links to the page it cites."""
    urls = {s["n"]: s["url"] for s in sources}
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m[1]}]]({urls[int(m[1])]})" if int(m[1]) in urls else m[0], answer)


def link_items(answer, items):
    """Each item mention the API found ({"item", "start", "end"}: the first
    mention of an item with a crafting tree) -> '[Iron Bars](?tree=Iron%20Bar)':
    a link to this dashboard's crafting tree tab for it (opens in a new
    browser tab)."""
    for m in sorted(items or [], key=lambda m: m["start"], reverse=True):  # from the end: offsets stay right
        text = answer[m["start"]:m["end"]]
        answer = answer[:m["start"]] + f"[{text}](?tree={quote(m['item'])})" + answer[m["end"]:]
    return answer


def status_badge(status):
    label, colour = STATUS.get(status, (status, "gray"))
    return f":{colour}-badge[{label}]"


def compare_sources(a, b):
    """Two source lists side by side: row i holds the i-th source of each, with
    whether that page also appears in the other list."""
    titles_a, titles_b = {s["title"] for s in a}, {s["title"] for s in b}
    rows = []
    for i in range(max(len(a), len(b))):
        sa = a[i] if i < len(a) else None
        sb = b[i] if i < len(b) else None
        rows.append({"#": i + 1,
                     "hybrid": sa["section"] if sa else "",  # the section path starts with the page
                     "in both (hybrid)": sa is not None and sa["title"] in titles_b,
                     "dense-only": sb["section"] if sb else "",
                     "in both (dense)": sb is not None and sb["title"] in titles_a})
    return rows


def call(method, path, **kw):
    with httpx.Client(base_url=API, timeout=600) as c:
        r = c.request(method, path, **kw)
    if r.status_code >= 400:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json()


def stream_events(path, body):
    """(event, data) pairs from a Server-Sent Events response, as they arrive."""
    with httpx.Client(base_url=API, timeout=600) as c, c.stream("POST", path, json=body) as r:
        if r.status_code >= 400:
            r.read()
            raise RuntimeError(f"{r.status_code}: {r.text}")
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                yield event, json.loads(line[len("data: "):])


def meta_line(ans, agent):
    """The answer's metadata on one line: status, model, time, searches, mode."""
    n = len(ans["searches"])
    parts = [status_badge(ans["status"]), f"🤖 {ans['model']}", f"⏱ {ans['seconds']} s",
             (f"🔎 {n} agent search{'es' if n != 1 else ''}" if agent else "🔎 one search"),
             f"📚 {len(ans['sources'])} sources, {sum(s['cited'] for s in ans['sources'])} cited"]
    if ans["lookup"]:
        parts.append("⚡ fast lookup")
    if ans["budget_forced"]:
        parts.append("✂️ reasoning stopped at the budget")
    return " · ".join(parts)


def main():
    import streamlit as st

    st.set_page_config(page_title="Terraria RAG", page_icon=str(ICON) if ICON.exists() else "⛏️",
                       layout="wide")
    if ICON.exists():  # inline, so it stays beside the title on a phone too; pixelated keeps the sprite sharp
        icon = base64.b64encode(ICON.read_bytes()).decode()
        st.markdown(f'<h1><img src="data:image/png;base64,{icon}" alt="Zenith" '
                    f'style="height:1.1em; vertical-align:-0.15em; image-rendering:pixelated; margin-right:0.3em">'
                    f'Terraria wiki assistant</h1>', unsafe_allow_html=True)
    else:
        st.title("⛏️ Terraria wiki assistant")
    st.caption("Answers from the Terraria Wiki with a local model, with citations. "
               "Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0.")

    with st.sidebar:
        st.header("Settings")
        agent = st.toggle("Agent mode", value=True,
                          help="the model searches the wiki again for what the first search missed "
                               "(slower; off = one search)")
        reasoning = st.radio("Reasoning", ["default", "on", "off"], horizontal=True,
                             help="default: on, but off for plain drops/stats lookups (fast)")
        mode = st.radio("Search", ["hybrid", "vector", "bm25"], horizontal=True,
                        format_func={"hybrid": "hybrid", "vector": "dense only", "bm25": "keyword only"}.get)
        k = st.slider("Wiki chunks given to the model", 2, 16, 8)
        compare = st.toggle("Compare retrieval: hybrid vs dense-only", help="sources only, no extra answer")
        st.divider()
        try:
            h = call("GET", "/v1/health")
            ok = h["model_server"]["ok"]
            st.markdown(f"**API** :green-badge[up] · **model server** "
                        f"{':green-badge[up]' if ok else ':red-badge[down]'}")
            st.caption(f"{h['index']['chunks']:,} chunks · index build {h['index']['build']}")
        except Exception as e:  # noqa: BLE001  (show any connection problem)
            st.error(f"API not reachable at {API}: {e}")

    # ?tree=<item> (the item links in an answer) opens on that item's tree.
    linked = st.query_params.get("tree")
    ask_tab, tree_tab = st.tabs(["💬 Ask", "🌳 Crafting tree"], default="🌳 Crafting tree" if linked else None)
    with tree_tab:
        tree_view(st, linked)
    with ask_tab:  # a readable column for text on a wide screen; full width on a phone
        _, mid, _ = st.columns([1, 3, 1])
        with mid:
            ask_view(st, k, reasoning, mode, agent, compare)


def ask_view(st, k, reasoning, mode, agent, compare):
    """Ask a question; watch the answer stream in; the answer card and its details."""
    with st.form("ask", border=False):
        question = st.text_input("Question", placeholder="How do I summon the Eye of Cthulhu?",
                                 label_visibility="collapsed")
        asked = st.form_submit_button("Ask", type="primary")
    if not asked or not question.strip():
        return
    body = {"question": question, "k": k, "mode": mode, "agent": agent,
            "think": {"default": None, "on": True, "off": False}[reasoning]}

    # While it is written: a status line above the answer card, the answer
    # streaming into the card. Afterwards the status line goes away and the
    # searches / reasoning move into "How the answer was found".
    status_slot = st.empty()
    card = st.container(border=True)
    with card:
        body_slot = st.empty()
    ans, thought, text, searches, events = None, [], [], [], 0
    status = "Searching the wiki…"
    status_slot.caption(f"⏳ {status}")
    try:
        for event, data in stream_events("/v1/ask/stream", body):
            events += 1
            if event == "search":
                searches.append(data)
                status_slot.caption(f"⏳ Agent search: **{data['query']}**")
            elif event == "sources":
                status_slot.caption(f"⏳ {len(data['sources'])} sources · "
                                    + ("writing…" if data["lookup"] else "thinking…"))
            elif event == "reasoning":
                thought.append(data["text"])
                if events % 25 == 0:  # don't redraw on every token
                    status_slot.caption(f"⏳ Thinking… ({len(''.join(thought).split())} words)")
            elif event == "answer":
                if not text:
                    status_slot.caption("⏳ Writing the answer…")
                text.append(data["text"])
                body_slot.markdown("".join(text) + " ▌")
            elif event == "done":
                ans = data
            elif event == "error":
                raise RuntimeError(f"{data['status']}: {data['detail']}")
    except Exception as e:  # noqa: BLE001
        status_slot.empty()
        body_slot.error(str(e))
        return
    status_slot.empty()

    # The answer: the card holds only the answer (and, if the wiki doesn't
    # cover it, the pages closest to the question).
    with body_slot.container():
        st.markdown(link_citations(link_items(ans["answer"], ans.get("items")), ans["sources"]))
        if ans["status"] == "not_found" and ans["closest_pages"]:
            st.info("Closest pages, to check by hand:\n\n"
                    + "\n".join(f"- [{p['title']}]({p['url']})" for p in ans["closest_pages"]))

    # The crafting tree of the item the question asks how to make.
    for item in ans.get("crafting_trees", [])[:2]:
        with st.expander(f"🌳 Crafting tree: {item}"):
            tree_frame(st, item)

    # Everything else is metadata: one grey line, then collapsible details.
    st.caption(meta_line(ans, agent))

    if searches or thought:
        with st.expander("How the answer was found"):
            if searches:
                st.markdown("**Agent searches**")
                for s in searches:
                    st.markdown(f"- {s['query']} → {', '.join(s['pages']) or 'nothing new'}")
            if thought:
                st.markdown("**Reasoning**")
                st.text("".join(thought).strip())

    sig = ans["signals"]
    with st.expander("Support signals"):
        c1, c2 = st.columns(2)
        c1.metric("Page named in the question", "yes" if sig["title_named"] else "no")
        c2.metric("Fact sources", ", ".join(sig["fact_sources"]) or "none")
        c3, c4 = st.columns(2)
        c3.metric("Sentences cited", f"{sig['citation_coverage']:.0%}")
        c4.metric("Sources cited", f"{len(sig['cited'])} of {len(ans['sources'])}")
        st.caption("Signals, not a confidence score: on the eval set none of them predicts a correct "
                   "answer well (DEVLOG §57). A page named in the question is the best one.")

    with st.expander(f"Sources ({len(ans['sources'])}, {len(sig['cited'])} cited)"):
        st.dataframe([{"#": s["n"], "cited": "✓" if s["cited"] else "", "page": s["title"],
                       "section": s["section"], "kind": s["kind"], "link": s["url"]} for s in ans["sources"]],
                     column_config={"link": st.column_config.LinkColumn("link", display_text="open")},
                     hide_index=True, width="stretch")

    if compare:
        with st.expander("Retrieval: hybrid vs dense-only", expanded=True):
            try:
                hyb = call("POST", "/v1/search", json={"question": question, "k": k, "mode": "hybrid"})
                den = call("POST", "/v1/search", json={"question": question, "k": k, "mode": "vector"})
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
                return
            st.dataframe(compare_sources(hyb["sources"], den["sources"]), hide_index=True, width="stretch")


def _recipes():
    import streamlit as st

    @st.cache_resource
    def load():
        import trees
        recipes = trees.load_recipes()
        return recipes, sorted(k for k in recipes if trees.crafting_recipes(k, recipes))
    return load()


def tree_frame(st, item, amount=1, depth=None):
    """The tree page of `item` (trees.as_html: wiki recipe data, every name
    HTML-escaped) in a frame; a wide tree scrolls sideways inside it."""
    import trees
    try:
        recipes, _ = _recipes()
    except FileNotFoundError:
        st.error(f"No recipes: {trees.FACTS} is missing (build it with facts.py).")
        return
    # the tree's own pan/zoom viewport (560 px) + toolbar + raw materials
    st.iframe(trees.as_html(item, recipes, amount, depth or trees.MAX_DEPTH), height=980)


def tree_view(st, linked=None):
    """An item's crafting tree, drawn like the wiki's (trees.py); `linked`
    (?tree=) picks the item."""
    import trees
    try:
        recipes, items = _recipes()
    except FileNotFoundError:
        st.error(f"No recipes: {trees.FACTS} is missing (build it with facts.py).")
        return
    start = trees.find_item(linked, recipes) if linked else "Zenith"
    item = st.selectbox("Item", items, index=items.index(start) if start in items else 0,
                        help="every item with a crafting recipe; type to search")
    c1, c2 = st.columns(2)
    depth = c1.slider("Levels", 1, trees.MAX_DEPTH, trees.MAX_DEPTH)
    amount = c2.number_input("How many", min_value=1, max_value=9999, value=1)
    tree_frame(st, item, int(amount), depth)
    st.caption("Sprites load from terraria.wiki.gg. Where an item has alternatives (Corruption / Crimson) "
               "the first recipe is shown. `uv run trees.py \"<item>\"` writes the same page to trees/.")


if __name__ == "__main__":
    main()
