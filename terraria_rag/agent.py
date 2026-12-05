"""Agent mode: the model searches the local wiki index itself before answering.

One-shot RAG searches once with the question; if the pages the answer needs
aren't in that top k (lists spread over several pages, "what next after X"),
the answer is incomplete. Here the model looks at what the first search found,
decides what is still missing and calls the search tool for it, a few times.
The answer is then written by the usual answering path (llm.generate) from
everything collected, so citations, reasoning model and budget stay the same.

Searches go to our own index (search.py), never to the live wiki.

The default since §75: the first planning prompt (AGENT_PROMPT_V1, searches
freely) plus a filter that keeps only the found excerpts the model says are
about each search (filter_found). On the 141 eval questions this equals
one-shot; on the multi-hop set it answers fully 79 % vs 50 % (§73).

Used through pipeline.retrieve (ask.py, the API and eval.py; --one-shot /
"agent": false turn it off).
"""
import json
import logging
import re
from typing import Any

from .llm import request_options
from .pipeline import format_sources
from .search import normalize

log = logging.getLogger("rag.agent")

AGENT_STEPS = 4    # model turns that may call the tool
SEARCH_K = 2       # chunks per agent search (the first search keeps its own k): the
                   # top 2 of a search by name are usually the page intro and main section
MAX_CHUNKS = 20    # all collected chunks (~9k tokens), so the answer prompt stays a sane size
STEP_TOKENS = 1024  # per planning turn; no reasoning, a tool call is short
THINK_STEP_TOKENS = 6144  # per planning turn with planner_think (§83): reasoning + the tool calls

# prompt="v2" (§73): search only for missing pieces. Fixed over-searching but
# under-searched multi-hop questions (79 → 67 %), so not the default.
AGENT_PROMPT = """You gather excerpts from the Terraria Wiki so that a later step can answer a question. You don't write the answer.

You get the question and the excerpts found so far. First check: do the excerpts already answer what the question asks? Usually they do. Then reply DONE without calling a tool. Extra excerpts the question doesn't need make the answer worse, not better.

Search only when a part of what the question asks for is missing. Typical case: the question asks about something the excerpts only point to by name, such as the NPC that sells an item, the boss that drops it, the item that summons a boss, or the material a recipe needs, and asks where to find it, how to get it or what it requires. Then look up that one thing by its wiki page name ("Mechanic", "Life Fruit", "Truffle Worm").

Don't search for things the question doesn't ask about: not the recipes of ingredients unless the question asks how to make them, not details of every item an excerpt mentions, not related items you can think of. Use what you know about Terraria only to name the page for a missing piece, not to collect more candidates.

Call one search per missing piece, with a short query about one thing. Don't repeat a search or search the page the excerpts already come from."""

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the local Terraria Wiki index; returns the best matching excerpts not seen yet.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "a short, specific search query"}},
            "required": ["query"],
        },
    },
}
TOOLS = [SEARCH_TOOL]

# The default agent setup (§75); eval.py --agent-options overrides it.
AGENT_DEFAULTS = {"prompt": "v1", "filter_found": True, "max_searches": 10}  # cap: §81

# Experiment options (§73); eval.py --agent-options.
SUFFICIENCY_PROMPT = """You check whether excerpts from the Terraria Wiki are enough to answer a question completely.

Reply SUFFICIENT if the excerpts contain everything the question asks for. Otherwise reply INSUFFICIENT: followed by what is missing, in a few words (at most two things). Don't answer the question."""

FILTER_PROMPT = """Question: {question}

A search for "{query}" found these excerpts:

{excerpts}

Which of these excerpts give information about "{query}" that the question needs? Reply with their numbers separated by commas, or NONE."""


def _fact_tool(name, description, arg):
    properties: dict[str, dict[str, Any]] = {arg: {"type": "string", "description": "exact wiki page name, e.g. \"King Slime\""}}
    if name in ("drops", "stats"):
        properties["mode"] = {"type": "string", "enum": ["classic", "expert", "master"],
                              "description": "only this difficulty (leave out for all)"}
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": [arg]}}}


# Fact tools (facts.py): exact infobox data, already resolved per difficulty.
FACT_TOOLS = [
    _fact_tool("drops", "Everything an enemy or boss drops, with rates per difficulty, groups and Treasure Bag contents.", "name"),
    _fact_tool("stats", "Health, damage, defense etc. of an enemy or boss per difficulty, plus its type and environment.", "name"),
    _fact_tool("recipe", "How an item is crafted: ingredients with amounts and the crafting station.", "item"),
    _fact_tool("conditions", "What makes an enemy, boss, NPC or event spawn, appear, move in or start: "
               "biome, layer, time, Hardmode, bosses defeated, special rules.", "name"),
    _fact_tool("progression", "What defeating a boss unlocks, and which bosses come next (optional or on the main path).", "name"),
    _fact_tool("bosses", "All bosses of a stage in progression order, each marked optional or on the main path. "
               "name: \"pre-hardmode\", \"hardmode\", \"event\" or \"all\".", "name"),
]
FACT_PROMPT = """

You can also look up exact data from the wiki's infoboxes, more reliable than reading tables: drops(name, mode) for what an enemy or boss drops and how often per difficulty, stats(name, mode) for its health, damage and defense, recipe(item) for how an item is crafted, conditions(name) for what makes an enemy, boss, NPC or event spawn, appear, move in or start, progression(name) for what a boss unlocks and what comes next, bosses(stage) for all bosses of a stage marked optional or not. Use them instead of a search when a missing piece is a drop, stat, recipe, spawn condition, progression step or boss list."""


# The first agent prompts (§27, §72): search freely. The default (§75), with
# filter_found removing what a search brings in that isn't about it.
AGENT_PROMPT_V1 = """You gather excerpts from the Terraria Wiki so that a later step can answer a question. You don't write the answer.

You get the question and the excerpts found so far. Decide what is still missing to answer it completely, for example: every item of a list the question asks for, each boss, NPC or item the excerpts only name, the next step of a progression, a requirement, a recipe ingredient.

To choose searches you may use what you know about Terraria: if you think a boss, item, NPC, biome or page belongs in the answer but isn't in the excerpts, search for it by name. The answer will only use what the searches find, so a wrong guess costs nothing but a search.

For each missing piece call search with a short, specific query about one thing; use wiki page names ("Queen Slime", "Duke Fishron", "Bosses"). You can call search several times at once. If a search finds nothing new, try a different, more specific query. Don't repeat a search.

When the excerpts cover the question, reply DONE without calling a tool."""

FACT_PROMPT_V1 = """

You can also look up exact data from the wiki's infoboxes, more reliable than reading tables: drops(name, mode) for what an enemy or boss drops and how often per difficulty, stats(name, mode) for its health, damage and defense, recipe(item) for how an item is crafted, conditions(name) for what makes an enemy, boss, NPC or event spawn, appear, move in or start, progression(name) for what a boss unlocks and what comes next, bosses(stage) for all bosses of a stage marked optional or not. Use them for questions about drops, stats, crafting, spawning, progression or boss lists, and for the items, bosses or ingredients an answer depends on."""


# prompt="v3" (§78): the default prompt plus a hint for "what next after X"
# questions, which searched X's own progression again instead of what beating
# X opens (next-after-skeletron never looked up the Dungeon's loot).
PROGRESSION_HINT = """

For a question about what to do after a boss, event or step: if the excerpts say that finishing it opens a place or makes something available (an area, a biome, NPCs, a shop, new items), search that place or thing by name together with what a player wants from it, for example "<place> loot" or "<NPC> shop", so the answer can say what is there."""
AGENT_PROMPT_V3 = AGENT_PROMPT_V1 + PROGRESSION_HINT

# prompt="v4" (§79): the same hint limited to one search. v3 searched 4 times
# on "what next" questions and the longer answers carried slips (§78).
PROGRESSION_HINT_ONE = """

For a question about what to do after a boss, event or step: if the excerpts say that finishing it opens a place or makes something available (an area, a biome, NPCs, a shop, new items) but don't say what is there, make one search for the most important such place or thing, by name together with what a player wants from it, for example "<place> loot". Only one search for this; don't look up every NPC or item it unlocks."""
AGENT_PROMPT_V4 = AGENT_PROMPT_V1 + PROGRESSION_HINT_ONE


def research(question, searcher, client, model, k=8, history=None, steps=AGENT_STEPS,
             on_search=lambda query, found: None, facts=None, mode="hybrid",
             max_searches=AGENT_DEFAULTS["max_searches"], stop_on_nothing_new=False, replace=False,
             filter_found=AGENT_DEFAULTS["filter_found"], sufficiency=False,
             prompt=AGENT_DEFAULTS["prompt"], keep_named=False, planner_think=False, **knobs):
    """Collect excerpts for the question: one normal search, then the model's own.

    Returns (results, trace). results are numbered in order ([1] first), the
    same numbering the answer prompt will use. trace: [{"query", "found": [ids]}],
    the first entry being the question itself. on_search(query, new_results) is
    called after every search or lookup, for printing. facts: a FactBook
    (facts.py) to offer the drops / stats / recipe tools and to add the fact
    sources the question clearly asks for up front, as one-shot does; None
    for search only. mode, knobs: passed to every search (search.py).

    Experiment options (§73; filter_found, prompt="v1" and max_searches=10
    are the defaults, AGENT_DEFAULTS, the rest off): max_searches caps the tool
    calls; stop_on_nothing_new ends the loop after a call that adds nothing;
    replace keeps at most k wiki chunks, agent results taking the place of
    the first search's lowest-ranked ones; filter_found keeps only the found
    excerpts the model says are about the query; sufficiency asks a separate
    "are these excerpts enough?" question before any search. keep_named
    (with filter_found): excerpts from a page the query names are always
    kept, only the rest is filtered (§74). prompt: "v1" (default, the first
    prompt), "v2" (searches only for missing pieces; under-searched, §73) or
    "v3" (v1 + a hint for "what next after X" questions, §78) or "v4" (that
    hint limited to one search, §79). planner_think: the planner reasons
    before choosing its searches (§83; same deterministic model)."""
    first_facts = facts.for_question(question) if facts else []
    first_chunks = searcher.search(question, k=k, mode=mode, history=history, **knobs)
    results = first_facts + first_chunks
    seen = {r["id"] for r in results}
    trace = [{"query": question, "found": [r["id"] for r in results]}]
    on_search(question, results)
    missing = ""
    if sufficiency:
        verdict = _ask(client, model, SUFFICIENCY_PROMPT,
                       f"Question: {question}\n\nExcerpts:\n\n{format_sources(results)}", 128).strip()
        trace[0]["check"] = verdict
        if not verdict.upper().startswith("INSUFFICIENT"):
            return results, trace
        missing = verdict.split(":", 1)[1].strip() if ":" in verdict else ""
    tools = TOOLS + (FACT_TOOLS if facts else [])
    if prompt == "v2":
        system = AGENT_PROMPT + (FACT_PROMPT if facts else "")
    else:
        planning = {"v3": AGENT_PROMPT_V3, "v4": AGENT_PROMPT_V4}.get(prompt, AGENT_PROMPT_V1)
        system = planning + (FACT_PROMPT_V1 if facts else "")
    messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {question}\n\nExcerpts found so far:\n\n{format_sources(results)}"
                                            + (f"\n\nA check found this missing: {missing}" if missing else "")}]
    asked = {question.strip().lower()}
    calls = 0

    for _ in range(steps):
        if len(results) >= MAX_CHUNKS or (max_searches is not None and calls >= max_searches):
            break
        reply = client.chat.completions.create(
            model=model, messages=messages, tools=tools,
            max_tokens=THINK_STEP_TOKENS if planner_think else STEP_TOKENS,
            **request_options(planner_think))
        message = reply.choices[0].message
        if not message.tool_calls:  # DONE, or it answered anyway: stop gathering
            break
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in message.tool_calls]})
        empty = False
        for call in message.tool_calls:
            label, found = _call(call, facts)
            if len(results) >= MAX_CHUNKS:  # say so: a silent "nothing new" misleads the model
                content = "Not done: the excerpt limit is reached."
            elif max_searches is not None and calls >= max_searches:
                content = "Not done: the search limit is reached. Reply DONE."
            elif label is None:
                content = "Not done: unknown tool or missing argument."
            elif label.lower() in asked:
                content = "Already done."
            else:
                asked.add(label.lower())
                calls += 1
                is_search = found is None
                if is_search:
                    found = searcher.search(label, k=SEARCH_K, mode=mode, history=history, **knobs)
                found = [r for r in found if r["id"] not in seen][:MAX_CHUNKS - len(results)]
                if filter_found and is_search and found:
                    found = _filter(client, model, question, label, found, keep_named)
                empty = empty or not found
                content = format_sources(found, start=len(results) + 1) if found else (
                    "Nothing new: the best matches are already in the excerpts." if call.function.name == "search"
                    else "No such data: check the exact page name, or search instead.")
                results += found
                seen.update(r["id"] for r in found)
                trace.append({"query": label, "found": [r["id"] for r in found]})
                on_search(label, found)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        if stop_on_nothing_new and empty:
            break
    if replace:  # at most k wiki chunks: agent results push out the first search's lowest-ranked ones
        added = [r for r in results[len(first_facts) + len(first_chunks):]]
        added_chunks = [r for r in added if r.get("kind") != "facts"][:k]
        keep = first_chunks[:max(0, k - len(added_chunks))]
        results = first_facts + keep + [r for r in added if r.get("kind") == "facts" or r in added_chunks]
    return results, trace


def _ask(client, model, system, user, max_tokens):
    reply = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens, **request_options(False))
    return reply.choices[0].message.content or ""


def _named(title, query):
    """Whether the query names the page: "Blade of Grass drop source" names
    "Blade of Grass" (whole words, case and punctuation ignored)."""
    t, q = normalize(title), normalize(query)
    return bool(t) and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q) is not None


def _filter(client, model, question, query, found, keep_named=False):
    """The found excerpts the model says are about the query (all of them if
    its reply can't be read). keep_named: excerpts from a page the query
    names are kept without asking; the model only judges the others."""
    if keep_named:
        named = [r for r in found if _named(r["title"], query)]
        rest = [r for r in found if r not in named]
        return [r for r in found if r in named or r in (_filter(client, model, question, query, rest) if rest else [])]
    reply = _ask(client, model, "You pick relevant excerpts. Reply only with numbers or NONE.",
                 FILTER_PROMPT.format(question=question, query=query, excerpts=format_sources(found)), 32)
    if reply.strip().upper().startswith("NONE"):
        return []
    picked = {int(n) for n in re.findall(r"\d+", reply)}
    kept = [r for i, r in enumerate(found, 1) if i in picked]
    return kept if picked else found


def _call(call, facts):
    """(label, results) for one tool call. A search returns (query, None): the
    caller runs it. A fact lookup returns ("drops(King Slime, expert)", [source]
    or []). (None, None) if the call is malformed or the tool unknown."""
    try:
        args = json.loads(call.function.arguments or "{}")
    except ValueError:
        return None, None
    if not isinstance(args, dict):
        return None, None
    name = call.function.name
    if name == "search":
        query = str(args.get("query", "")).strip()
        return (query or None), None
    if facts is None or name not in ("drops", "stats", "recipe", "conditions", "progression", "bosses"):
        return None, None
    target = str(args.get("item" if name == "recipe" else "name", "")).strip()
    mode = args.get("mode") if args.get("mode") in ("classic", "expert", "master") else None
    if not target:
        return None, None
    source = facts.lookup(name, target, mode)
    return f"{name}({target}{', ' + mode if mode else ''})", [source] if source else []
