"""Streamlit dashboard for terraria-rag; talks to the HTTP API (api.py) (DEVLOG §60).

    uv run uvicorn api:app --host 127.0.0.1 --port 8000      # the API
    uv run --group ui streamlit run dashboard.py              # this page

Ask a question and watch it being answered (POST /v1/ask/stream): the agent's
searches, the model thinking, then the answer word by word. Then the answer
with clickable citations, its status and support signals, the ranked sources
(cited ones marked), the closest pages for a "not found" answer, and
optionally the retrieval of hybrid vs dense-only search side by side
(POST /v1/search: sources only, no model).
"""
import json
import os
import re

import httpx

API = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")
STATUS = {"answered": ("Answered", "green"), "partial": ("Partly answered", "orange"),
          "not_found": ("Not found in the wiki", "red")}


def link_citations(answer, sources):
    """'[3]' -> '[[3]](url)': each citation links to the page it cites."""
    urls = {s["n"]: s["url"] for s in sources}
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m[1]}]]({urls[int(m[1])]})" if int(m[1]) in urls else m[0], answer)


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


def main():
    import streamlit as st

    st.set_page_config(page_title="Terraria RAG", page_icon="⛏️", layout="wide")
    st.title("Terraria wiki assistant")
    st.caption("Answers from the Terraria Wiki with a local model, with citations. "
               "Wiki content: Terraria Wiki contributors, CC BY-NC-SA 4.0.")

    with st.sidebar:
        st.header("Settings")
        k = st.slider("Wiki chunks given to the model", 2, 16, 8)
        reasoning = st.radio("Reasoning", ["default", "on", "off"], horizontal=True,
                             help="default: on, but off for plain drops/stats lookups (fast)")
        mode = st.radio("Search", ["hybrid", "vector", "bm25"], horizontal=True,
                        format_func={"hybrid": "hybrid", "vector": "dense only", "bm25": "keyword only"}.get)
        agent = st.toggle("Agent mode", value=True,
                          help="the model searches the wiki again for what the first search missed "
                               "(slower; off = one search)")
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

    question = st.text_input("Question", placeholder="How do I summon the Eye of Cthulhu?")
    if not st.button("Ask", type="primary", disabled=not question.strip()):
        return
    body = {"question": question, "k": k, "mode": mode, "agent": agent,
            "think": {"default": None, "on": True, "off": False}[reasoning]}
    progress = st.status("Searching the wiki…", expanded=False)
    answer_box = st.empty()
    ans, thought, text, events = None, [], [], 0
    try:
        for event, data in stream_events("/v1/ask/stream", body):
            events += 1
            if event == "search":
                progress.write(f"Searched **{data['query']}** → {', '.join(data['pages']) or 'nothing new'}")
                progress.update(label=f"Searching: {data['query']}…")
            elif event == "sources":
                progress.update(label=f"{len(data['sources'])} sources · "
                                      + ("writing…" if data["lookup"] else "thinking…"))
            elif event == "reasoning":
                thought.append(data["text"])
                if events % 25 == 0:  # don't redraw on every token
                    progress.update(label=f"Thinking… ({len(''.join(thought).split())} words)")
            elif event == "answer":
                if not text:
                    progress.update(label="Writing the answer…")
                text.append(data["text"])
                answer_box.markdown("".join(text) + " ▌")
            elif event == "done":
                ans = data
            elif event == "error":
                raise RuntimeError(f"{data['status']}: {data['detail']}")
    except Exception as e:  # noqa: BLE001
        progress.update(label="Failed", state="error")
        st.error(str(e))
        return
    if thought:
        with progress:
            st.caption("Reasoning")
            st.text("".join(thought).strip())
    searched = f"{len(ans['searches'])} agent search{'es' if len(ans['searches']) != 1 else ''}" if agent else "one search"
    progress.update(label=f"Done · {searched} · {ans['seconds']} s", state="complete")
    answer_box.empty()

    st.markdown(f"{status_badge(ans['status'])} · {ans['seconds']} s · {ans['model']}"
                + (" · fast lookup" if ans["lookup"] else "")
                + (" · reasoning stopped at the budget" if ans["budget_forced"] else ""))
    st.markdown(link_citations(ans["answer"], ans["sources"]))

    if ans["status"] == "not_found":
        st.subheader("Closest pages, to check by hand")
        for p in ans["closest_pages"]:
            st.markdown(f"- [{p['title']}]({p['url']})")

    sig = ans["signals"]
    st.subheader("Support")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Page named in the question", "yes" if sig["title_named"] else "no")
    c2.metric("Fact sources", ", ".join(sig["fact_sources"]) or "none")
    c3.metric("Sentences cited", f"{sig['citation_coverage']:.0%}")
    c4.metric("Sources cited", f"{len(sig['cited'])} of {len(ans['sources'])}")
    st.caption("Signals, not a confidence score: on the eval set none of them predicts a correct "
               "answer well (DEVLOG §57). A page named in the question is the best one.")

    st.subheader("Sources")
    st.dataframe([{"#": s["n"], "cited": "✓" if s["cited"] else "", "page": s["title"], "section": s["section"],
                   "kind": s["kind"], "link": s["url"]} for s in ans["sources"]],
                 column_config={"link": st.column_config.LinkColumn("link", display_text="open")},
                 hide_index=True, width="stretch")

    if compare:
        st.subheader("Retrieval: hybrid vs dense-only")
        try:
            hyb = call("POST", "/v1/search", json={"question": question, "k": k, "mode": "hybrid"})
            den = call("POST", "/v1/search", json={"question": question, "k": k, "mode": "vector"})
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
            return
        st.dataframe(compare_sources(hyb["sources"], den["sources"]), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
