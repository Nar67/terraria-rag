#!/usr/bin/env python3
"""Answer Terraria questions from the wiki with the local model.

Usage:
    uv run rag ask "how do I summon the Eye of Cthulhu"
    uv run rag ask                                  # ask several questions in a row
    uv run rag ask "Zenith recipe" --show-sources   # also print the retrieved chunks
    uv run rag ask "Zenith recipe" --dry-run        # print the prompt, call nothing
    uv run rag ask "best pre-hardmode armor" --think
    uv run rag ask "Zenith recipe" --one-shot       # one search, no agent (faster)

How it works: search.py finds the top chunks (hybrid search); in agent mode
(the default, agent.py) the model then searches the local index for what is
still missing, keeping only excerpts about each search. The sources go into
the prompt numbered [1], [2], ..., and the model answers from them only,
citing the numbers. The cited wiki pages are listed under the answer.

The model is any OpenAI-compatible chat server (llm.py):
- RAG_LLM_URL    server address (default http://localhost:11434/v1, Ollama)
- RAG_LLM_MODEL  model name; set it empty to use the first model the server
                 lists. Default: qwen3.5-9b-rag-think when the model reasons
                 (the default, or --think; models/Modelfile.think) and
                 qwen3.5-9b-rag with --no-think (models/Modelfile)
- RAG_LLM_KEY    API key, if the server needs one
- RAG_LLM_TIMEOUT  seconds to wait for the server (default 300)

--think / --no-think switch reasoning on or off (sent both as the Qwen3
"chat_template_kwargs" flag and, for --no-think, as reasoning_effort "none",
which is what Ollama honours). Without either flag nothing extra is sent and
the server's default applies (Qwen3.5 reasons). Reasoning longer than
REASONING_BUDGET tokens is stopped and the model made to answer (Ollama only).

The answer path itself (search, fact sources, lookups, prompt) is in
pipeline.py, shared with api.py and eval.py; the model calls are in llm.py.
"""

import argparse
import logging
import sys

import openai

from .config import add_logging_args, setup_logging
from .llm import REASONING_BUDGET, explain, generate, make_client, pick_model
from .pipeline import build_messages, prepare
from .search import Searcher
from .signals import answer_signals, closest_pages  # §57

log = logging.getLogger("rag.ask")

DIM, RESET = "\033[2m", "\033[0m"


def stream_answer(client, model, messages, think, temperature):
    """Print the reasoning (dimmed) and the answer as they arrive; return the answer."""
    def show_reasoning(text):
        print(f"{DIM}{text}{RESET}", end="", flush=True)

    def show_answer(text):
        print(text, end="", flush=True)

    result = generate(client, model, messages, think, temperature,
                      on_reasoning=show_reasoning, on_answer=show_answer)
    if result["budget_forced"]:
        print(f"\n{DIM}(reasoning stopped at {REASONING_BUDGET} tokens and the answer forced){RESET}", end="")
    if result["cut_off"]:
        print(f"\n{DIM}(answer cut off at the token limit){RESET}", end="")
    print()
    return result["answer"]


def ask(question, searcher, client, model, args, planner=None, book=None):
    """Answer one question. planner: the model that chooses searches in --agent
    mode. book: the FactBook (facts.py), None with --no-facts."""
    agent = None
    if args.agent and not args.dry_run:  # --dry-run calls no model, so no agent searches
        def show_search(query, found):
            titles = ", ".join(dict.fromkeys(r["title"] for r in found)) or "nothing new"
            print(f"{DIM}search: {query}  ->  {len(found)} chunks: {titles}{RESET}")
        agent = {"client": client, "planner": planner, "on_search": show_search}
    results, lookup = prepare(question, searcher, book, args.k, args.mode, args.history,
                              args.fast_lookups, args.think, agent)
    if agent:
        print()
    if args.show_sources or args.dry_run:
        include = searcher.query_plan(question, args.history)[2]
        print(f"{DIM}retrieved {len(results)} chunks (history {'included' if include else 'left out'}):{RESET}")
        for n, r in enumerate(results, 1):
            print(f"{DIM}  [{n}] {r['id']} [{r['kind']}]  {' | '.join(r['sections'])}{RESET}")
        print()
    if not results:
        print("No matching wiki excerpts found.")
        return
    messages = build_messages(question, results, lookup)
    if args.dry_run:
        for m in messages:
            print(f"----- {m['role']} -----\n{m['content']}\n")
        return

    if lookup:
        model = pick_model(client, think=False)
    answer = stream_answer(client, model, messages, False if lookup else args.think, args.temperature)
    sig = answer_signals(question, results, answer)
    if sig["status"] == "not_found":
        # a structured "I don't know": what the search came closest with (§57)
        print(f"\n{DIM}Not found in the wiki excerpts. Closest pages, to check by hand:{RESET}")
        for p in closest_pages(results):
            print(f"{DIM}  - {p['title']} — {p['url']}{RESET}")
        return
    support = [f"status {sig['status']}",
               "page named in the question" if sig["title_named"] else "no page named in the question",
               f"fact sources: {', '.join(sig['fact_sources'])}" if sig["fact_sources"] else "no fact source",
               f"{sig['citation_coverage']:.0%} of sentences cited"]
    print(f"\n{DIM}Support: {'; '.join(support)}{RESET}")
    cited = sig["cited"]
    print(f"\n{DIM}Sources (Terraria Wiki, CC BY-NC-SA 4.0):{RESET}")
    shown = cited or range(1, len(results) + 1)
    seen = set()
    for n in shown:
        r = results[n - 1]
        label = " | ".join(r["sections"])
        if (r["url"], label) in seen:
            continue
        seen.add((r["url"], label))
        print(f"{DIM}  [{n}] {label} — {r['url']}{RESET}")
    if not cited:
        print(f"{DIM}  (the answer cited no source; all retrieved chunks are listed){RESET}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*", help="leave out to ask questions one after another")
    ap.add_argument("-k", type=int, default=8, help="chunks given to the model (default 8)")
    ap.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--history", dest="history", action="store_true", default=None,
                       help="always include History chunks")
    group.add_argument("--no-history", dest="history", action="store_false",
                       help="never include History chunks")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", default=None,
                       help="ask the model to reason before answering (slower)")
    think.add_argument("--no-think", dest="think", action="store_false",
                       help="ask the model not to reason")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature (default: the model's own setting)")
    ap.add_argument("--show-sources", action="store_true", help="list the retrieved chunks before the answer")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and stop; no model needed")
    ap.add_argument("--one-shot", dest="agent", action="store_false",
                    help="search once with the question; by default the model searches the local index "
                         "for what is missing before answering (agent mode, agent.py)")
    ap.add_argument("--no-facts", dest="facts", action="store_false",
                    help="don't add fact sources (NPC stats, drops, recipes from facts.py)")
    ap.add_argument("--no-fast-lookups", dest="fast_lookups", action="store_false",
                    help="reason on drops/stats lookups too (by default they are answered without reasoning)")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)

    searcher = Searcher()
    from .facts import open_factbook
    book = open_factbook(args.facts)
    client = make_client()

    model = planner = None

    def run(question):
        """Answer one question; return an error message instead of raising."""
        nonlocal model, planner
        try:
            if model is None and not args.dry_run:
                model = pick_model(client, args.think)
            if args.agent and not args.dry_run and planner is None:  # choosing searches needs no reasoning: fast, repeatable
                planner = pick_model(client, think=False)
            ask(question, searcher, client, model, args, planner, book)
        except openai.OpenAIError as e:
            message = explain(e)
            if message is None:
                raise
            return message
        return None

    if args.question:
        error = run(" ".join(args.question))
        if error:
            log.error(error)
            sys.exit(1)
        return
    print("Ask about Terraria (empty line or Ctrl-D to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        try:
            error = run(question)
        except KeyboardInterrupt:  # Ctrl-C stops this answer, not the session
            print("\n(stopped)")
            continue
        if error:
            log.error(error)


if __name__ == "__main__":
    main()
