"""From a question to what the model sees: sources, lookup mode and prompt.

One path for every caller (DEVLOG §68): ask.py, api.py and eval.py all go
through retrieve() and for_model(), so the evaluation measures exactly what
the CLI and the API serve.

- retrieve: hybrid search (search.py), with the fact sources the question
  clearly asks for first (facts.py); or, in agent mode, the model's own
  searches (agent.py). Retrieval is scored on this list.
- for_model: for plain drops/stats lookups (§47-48), only the fact source and
  the chunks that don't repeat its infobox; the model then answers without
  reasoning, with the lookup rules added to the prompt.
- build_messages: the numbered sources and the question.
"""

SYSTEM_PROMPT = """You answer questions about the game Terraria using excerpts from the Terraria Wiki.

Rules:
- Use only the numbered sources given with the question. Do not add facts from memory.
- If the sources do not contain the answer, say that the wiki excerpts don't cover it, and stop. Do not guess.
- Cite the sources you used with their numbers in square brackets, like [2] or [1][4], right after the fact they support.
- Sources marked "history" are changelogs of past game versions. Use them only for questions about versions or changes, and never present an old value as the current one.
- Sources marked "facts" are read from the wiki's own infobox tables and already sorted by difficulty. When one answers the question, take the value from it; don't re-derive it from the other excerpts.
- Values often differ by difficulty (Classic / Expert / Master) or platform; say so when it matters.
- State the requirements the sources give: whether something is Hardmode-only, needs a boss to be defeated first, or depends on the biome, layer, time of day or an event.
- Be direct and short. Use a list for recipes, steps and drops.
- For drops, give each item's drop chance, and its quantity, when the sources list them; if the chances differ by difficulty, say which difficulty each one is for."""

def format_sources(results, start=1):
    """The excerpts as the model sees them, numbered from start."""
    parts = []
    for n, r in enumerate(results, start):
        tag = f" ({r['kind']})" if r["kind"] in ("history", "facts") else ""
        # The chunk text starts with its section path, which names the page.
        parts.append(f"[{n}]{tag} {r['url']}\n{r['text']}")
    return "\n\n".join(parts)


# Fast path for plain lookups (DEVLOG §47, experiment): when the only fact
# sources are drops / stats / recipes, the answer is a copy of them. Reasoning
# then mostly re-checks them against the wiki chunks (median 40 s); without
# reasoning it took 5 s but added facts from memory (§32), hence these rules.
# Recipes stay on the reasoning path: without it the model listed the
# Celestial Sigil's use conditions as crafting requirements, and "Scale Mail
# or Shell?" got routed by its recipes and invented set totals (§47).
LOOKUP_KINDS = ("drops", "stats")
# The raw infobox section each lookup repeats, all modes at once
INFOBOX_SECTION = {"drops": "[Drops]", "stats": "[Statistics]"}
LOOKUP_RULES = """

This question is a lookup that the source marked "facts" answers. Answer from that source:
- Copy every value as it is written there: names, numbers, chances, quantities, difficulty modes and conditions. Keep its grouping, such as "one of the following" or "in the Treasure Bag".
- Add nothing the sources don't say: no explanations, formulas, tips or comparisons from memory.
- Use the other excerpts only for a part of the question the facts source doesn't cover.
- Cite the facts source's number, like [1], after the values you take from it."""


def is_lookup(results):
    """Whether the fact sources are all drops / stats / recipe lookups."""
    facts = [r for r in results if r["kind"] == "facts"]
    return bool(facts) and all(r["id"].split(":")[1] in LOOKUP_KINDS for r in facts)


def lookup_sources(results):
    """The sources for a lookup: without the raw infobox chunks of the same
    page (or its strategy guide) that repeat the fact source's drops or
    stats for every mode. Without reasoning the model copied from those
    instead: Master-only drops in an Expert list (king-slime-expert, §47)."""
    repeated = set()
    for r in results:
        if r["kind"] == "facts":
            kind = r["id"].split(":")[1]
            repeated |= {(page, INFOBOX_SECTION[kind]) for page in (r["title"], f"Guide : {r['title']} strategies")}
    return [r for r in results
            if r["kind"] == "facts" or not any(r["title"] == page and section in r["text"] for page, section in repeated)]


def build_messages(question, results, lookup=False):
    user = f"Sources:\n\n{format_sources(results)}\n\nQuestion: {question}"
    system = SYSTEM_PROMPT + (LOOKUP_RULES if lookup else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def retrieve(question, searcher, book=None, k=8, mode="hybrid", history=None, agent=None, **knobs):
    """(results, agent_trace): the sources for a question, best first.

    book: the FactBook (facts.py), None for no fact sources. agent: None for
    one search, or {"client", "planner", "on_search"?} to let the model search
    several times (agent.py); the trace is then its searches, else None.
    knobs: search tuning (search.TUNING names), for eval.py's experiments."""
    if agent:
        from .agent import research
        return research(question, searcher, agent["client"], agent["planner"], k=k, history=history,
                        on_search=agent.get("on_search", lambda query, found: None), facts=book,
                        **agent.get("options", {}),
                        mode=mode, **knobs)
    results = searcher.search(question, k=k, mode=mode, history=history, **knobs)
    if book is not None:  # resolved stats/drops/recipes first, then the chunks
        results = book.for_question(question) + results
    return results, None


def for_model(results, fast_lookups=True, think=None):
    """(sources, lookup): what the model is given, and whether it is a fast
    lookup (answered without reasoning, with LOOKUP_RULES)."""
    lookup = fast_lookups and think is not True and is_lookup(results)
    return (lookup_sources(results) if lookup else results), lookup


def prepare(question, searcher, book=None, k=8, mode="hybrid", history=None, fast_lookups=True, think=None,
            agent=None):
    """retrieve + for_model: (sources, lookup)."""
    results, _ = retrieve(question, searcher, book, k, mode, history, agent)
    return for_model(results, fast_lookups, think)
