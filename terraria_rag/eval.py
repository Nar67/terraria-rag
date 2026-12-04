#!/usr/bin/env python3
"""Score retrieval (and optionally answers) on the questions in eval/questions.jsonl.

Usage:
    uv run rag eval                      # retrieval only, hybrid search, k=8
    uv run rag eval --mode bm25 -k 5     # compare search modes and depths
    uv run rag eval --misses             # also list what was retrieved for failures
    uv run rag eval --only misspelled    # one category, or a question id
    uv run rag eval --save runs/base.json
    uv run rag eval --answers            # also ask the model (see ask.py for RAG_LLM_*);
                                        # agent mode (agent.py) unless --one-shot

Retrieval, per answerable question:
- page hit: a retrieved chunk comes from one of the expected pages (or,
  when the question has "targets", from the expected page *and section*)
- rank: position of the first such chunk (summarised as MRR, mean 1/rank)
- evidence: share of the question's evidence strings found in the retrieved
  chunks' text (case-insensitive). 1.0 means everything the answer needs
  reached the prompt.
- ctx prec (context precision): share of the retrieved wiki chunks (fact
  sources not counted) that hold any evidence string. Low is expected for
  list and progression questions; §71 has it per k.
- history: whether History chunks were switched on, against whether the
  question is about versions.

Answers (--answers): each expected fact ("a|b" means a or b) must appear in
the model's answer; out-of-scope questions pass when the answer says the wiki
doesn't cover it. A plain text match is a rough judge: read the answers of
the questions it fails before trusting the number.

Question format (one JSON object per line):
  {"id", "category", "question", "pages": [...], "evidence": [...],
   "answer": [...], "history": true?, "answerable": false?,
   "targets": [{"page": ..., "section": ...}]?, "wrong": [regex, ...]?}
"evidence" and "answer" items may hold alternatives: "a|b".
"wrong" holds known mistakes (case-insensitive regexes) a correct answer must
not contain; each one found counts like a missing fact.
"""
import argparse
import json
import logging
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from .config import HERE, SEARCH_INDEX_DIR, Progress, add_logging_args, setup_logging
from .pipeline import for_model, retrieve
from .search import TUNING, Searcher
from .signals import REFUSAL, answer_signals  # shared with ask.py (§57)

log = logging.getLogger("rag.eval")

QUESTIONS = HERE / "eval" / "questions.jsonl"
# Phrases that count as "the wiki doesn't cover this" for out-of-scope questions.


def norm_title(title):
    """'Guide : Class setups' and 'Guide:Class setups' compare equal."""
    return re.sub(r"\s*:\s*", ":", title).strip().lower()


def load_questions(path, only):
    questions = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if only:
        questions = [q for q in questions if only in (q["id"], q["category"])]
    if not questions:
        sys.exit(f"no questions match {only!r}" if only else f"no questions in {path}")
    return questions


def targets(q):
    """Where a good chunk may come from: [{"page": ..., "section": ...?}].

    "targets" in the question wins; otherwise every page in "pages", any
    section. A section matches when it is part of the chunk's section path,
    so "Pre- Wall of Flesh" matches "Guide : Class setups > Pre- Wall of Flesh"."""
    return q.get("targets") or [{"page": p} for p in q["pages"]]


def hits_target(result, q):
    title = norm_title(result["title"])
    for t in targets(q):
        if norm_title(t["page"]) != title:
            continue
        if "section" not in t or any(t["section"].lower() in s.lower() for s in result["sections"]):
            return True
    return False


def score_retrieval(q, results):
    rank = next((i for i, r in enumerate(results, 1) if hits_target(r, q)), None)
    text = "\n".join(r["text"] for r in results).lower()
    # An evidence item "a|b" is found when either alternative is.
    found = [e for e in q["evidence"] if any(alt.strip().lower() in text for alt in e.split("|"))]
    # context precision: share of the wiki chunks (fact sources aside) holding any evidence
    chunks = [r["text"].lower() for r in results if r.get("kind") != "facts"]
    useful = [c for c in chunks if any(alt.strip().lower() in c for e in q["evidence"] for alt in e.split("|"))]
    return {
        "page_hit": rank is not None,
        "rank": rank,
        "evidence": len(found) / len(q["evidence"]),
        "missing_evidence": [e for e in q["evidence"] if e not in found],
        "precision": len(useful) / len(chunks) if chunks else 0.0,
    }


def norm_fact_text(text):
    """Lowercase text with formatting differences removed: curly quotes,
    × for x, markdown emphasis, thousands separators (42,000 -> 42000) and
    the space in "200 %"."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("×", " x ")
    text = re.sub(r"[*_`]", "", text)
    text = re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d) +%", "%", text)
    return re.sub(r"\s+", " ", text)


def fact_pattern(alt):
    """A regex for one expected fact. Words match as before, anywhere ("night"
    finds "nighttime"), and each may be plural ("Key of Light" finds "Keys of
    Light"); numbers at either end must be whole ("5" isn't inside "15")."""
    text = norm_fact_text(alt.strip())
    parts = []
    for token in re.findall(r"\w+|[^\w\s]+|\s+", text):
        if token.isspace():
            parts.append(r"\s+")
        elif token.isalpha():
            parts.append(re.escape(token) + "(?:e?s)?")
        else:
            parts.append(re.escape(token))
    before = r"(?<![\d.])" if text[:1].isdigit() else ""
    after = r"(?!\.?\d)" if text[-1:].isdigit() else ""
    return re.compile(before + "".join(parts) + after)


def fact_found(fact, answer):
    answer = norm_fact_text(answer)
    return any(fact_pattern(alt).search(answer) for alt in fact.split("|"))


def ask_model(question, results, client, model, think=None, temperature=None, max_tokens=None, seed=None,
              budget=None, lookup=False):
    """The model's answer (reasoning left out) and whether the reasoning budget
    had to force it, through the same code path as ask.py and the API.

    temperature None: the model's own setting. max_tokens: output cap including
    reasoning; None uses ask.py's cap. seed: repeatable runs with a sampling model.
    budget: reasoning budget; None uses ask.py's REASONING_BUDGET."""
    from .llm import generate  # only needed with --answers
    from .pipeline import build_messages

    result = generate(client, model, build_messages(question, results, lookup), think, temperature, seed, max_tokens,
                      budget=budget)
    if result["budget_forced"]:
        log.info(f"reasoning budget reached, answer forced: {question[:60]}")
    if result["cut_off"]:
        log.warning(f"answer cut off: {question[:60]}")
    return result["answer"], result["budget_forced"]


def score_answer(q, answer):
    if q.get("answerable", True) is False:
        return {"facts": 1.0 if REFUSAL.search(answer) else 0.0, "missing_facts": []}
    missing = [f for f in q["answer"] if not fact_found(f, answer)]
    # a known mistake costs as much as a missing fact: the expected number can
    # be present and still be explained wrongly (plantera-health-expert, §46)
    wrong = [w for w in q.get("wrong", []) if re.search(w, answer, re.I)]
    return {"facts": max(0.0, 1 - (len(missing) + len(wrong)) / len(q["answer"])), "missing_facts": missing,
            "wrong_facts": wrong, "cites": bool(re.search(r"\[\d+\]", answer))}


def relative(path):
    """A path relative to the project when it is inside it, for run files."""
    path = Path(path).resolve()
    return str(path.relative_to(HERE)) if path.is_relative_to(HERE) else str(path)


def run_index(searcher):
    """Which chunk index a run searched: its directory, build stamp and
    chunking strategy (DEVLOG §67), saved with the run."""
    meta = searcher.collection.metadata or {}
    return {"index": relative(SEARCH_INDEX_DIR), "build": meta.get("build"),
            "strategy": meta.get("strategy", "structure")}


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else float("nan")


def summarise(rows, answers):
    """Per-category and overall averages."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
        groups["ALL"].append(row)
    lines = []
    header = f"{'category':<16}{'n':>3}  {'hit@k':>6}  {'MRR':>5}  {'evidence':>8}  {'all ev.':>7}  {'ctx prec':>8}  {'hist ok':>7}"
    if answers:
        header += f"  {'facts':>5}  {'all f.':>6}"
    lines.append(header)
    order = sorted(k for k in groups if k != "ALL") + ["ALL"]
    for name in order:
        g = groups[name]
        ret = [r for r in g if r["answerable"]]
        line = f"{name:<16}{len(g):>3}"
        if ret:
            line += (f"  {mean(r['page_hit'] for r in ret):>6.0%}"
                     f"  {mean(1 / r['rank'] if r['rank'] else 0 for r in ret):>5.2f}"
                     f"  {mean(r['evidence'] for r in ret):>8.0%}"
                     f"  {mean(r['evidence'] == 1 for r in ret):>7.0%}"
                     + (f"  {mean(r['precision'] for r in ret):>8.0%}" if all("precision" in r for r in ret)
                        else f"  {'-':>8}")
                     + f"  {mean(r['history_ok'] for r in ret):>7.0%}")
        else:
            line += f"  {'-':>6}  {'-':>5}  {'-':>8}  {'-':>7}  {'-':>8}  {'-':>7}"
        if answers:
            scored = [r for r in g if "facts" in r]
            if scored:
                line += f"  {mean(r['facts'] for r in scored):>5.0%}  {mean(r['facts'] == 1 for r in scored):>6.0%}"
        lines.append(line)
    return "\n".join(lines)


AGENT_OPTIONS = {"max_searches": int, "stop_on_nothing_new": bool, "replace": bool, "filter_found": bool,
                 "sufficiency": bool, "prompt": str, "keep_named": bool,
                 "planner_think": bool}


def parse_agent_options(text):
    """"max_searches=2,replace,filter_found=false" ->
    {"max_searches": 2, "replace": True, "filter_found": False}."""
    options = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, value = part.partition("=")
        if name not in AGENT_OPTIONS:
            raise argparse.ArgumentTypeError(f"unknown agent option {name!r} (known: {', '.join(AGENT_OPTIONS)})")
        kind = AGENT_OPTIONS[name]
        if kind is bool:  # "filter_found" or "filter_found=false"
            options[name] = value.strip().lower() not in ("0", "false", "no", "off")
        else:
            options[name] = kind(value)
    return options


def agent_settings(args):
    """The agent options a run really used: agent.py's defaults plus --agent-options."""
    if not args.agent:
        return {}
    from .agent import AGENT_DEFAULTS  # imports the model client: only in agent runs
    return {**AGENT_DEFAULTS, **args.agent_options}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", type=int, default=8, help="chunks retrieved per question (default 8, as ask.py)")
    ap.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    ap.add_argument("--pool", type=int, help="depth of each ranking before merging (default: search.TUNING)")
    ap.add_argument("--vector-weight", type=float, help="weight of the vector ranking; BM25 has 1")
    ap.add_argument("--title-boost", type=float, help="bonus for chunks whose page title is in the question")
    ap.add_argument("--trivia-weight", type=float, help="score factor for Trivia-only chunks")
    ap.add_argument("--title-max-share", type=float, help="no title boost for titles in more than this share of chunks")
    ap.add_argument("--spell-cutoff", type=float, help="similarity needed to correct an unknown word (0 = off)")
    ap.add_argument("--rerank", help="cross-encoder (fastembed name) re-scoring the top --rerank-pool fused chunks")
    ap.add_argument("--rerank-pool", type=int, help="fused candidates the reranker scores (default 20)")
    ap.add_argument("--rerank-weight", type=float,
                    help="blend the reranker's order with the fused order at this weight (fused = 1); default: reranker order alone")
    ap.add_argument("--part-title-weight", type=float,
                    help="score factor for pages named only as part of a longer title in the question (default 0.5, 1 = off)")
    ap.add_argument("--dedup", type=float, help="skip chunks that copy an already picked one: share of word 5-grams (default 0.9, 0 = off)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--only", help="run one category or one question id")
    ap.add_argument("--misses", action="store_true", help="list the retrieved chunks of imperfect questions")
    ap.add_argument("--answers", action="store_true", help="also ask the model and check the answers")
    agent_mode = ap.add_mutually_exclusive_group()
    agent_mode.add_argument("--agent", dest="agent", action="store_true", default=None,
                            help="retrieve with agent mode (the model searches several times, agent.py); the "
                                 "default with --answers; retrieval scores then cover all collected chunks")
    agent_mode.add_argument("--one-shot", dest="agent", action="store_false",
                            help="one search per question, no agent (the default without --answers)")
    ap.add_argument("--agent-options", type=parse_agent_options, default={},
                    help="with --agent, experiment options (§73), comma-separated: max_searches=N, "
                         "stop_on_nothing_new, replace, filter_found, keep_named, sufficiency, planner_think, prompt=v1|v2|v3|v4")
    ap.add_argument("--temperature", default="model",
                    help='with --answers: sampling temperature; "model" (default) sends none, so the '
                         "model's own setting (e.g. from an Ollama Modelfile) applies")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", default=None, help="with --answers: model reasons first")
    think.add_argument("--no-think", dest="think", action="store_false", help="with --answers: no reasoning (faster)")
    ap.add_argument("--seed", type=int, help="with --answers: sampling seed, for repeatable runs when the model samples")
    ap.add_argument("--max-tokens", type=int,
                    help="with --answers: output cap including reasoning (default: ask.py's, 1024 / 4096). "
                         "Overrides the Modelfile's num_predict for these requests.")
    ap.add_argument("--budget", type=int,
                    help="with --answers: reasoning budget in tokens (default: ask.py's REASONING_BUDGET, 3072)")
    ap.add_argument("--no-fast-lookups", dest="fast_lookups", action="store_false",
                    help="with --answers: reason on drops/stats lookups too (by default: no reasoning, lookup rules, §47-48)")
    ap.add_argument("--no-facts", dest="facts", action="store_false",
                    help="don't add fact sources (NPC stats, drops, recipes from facts.py)")
    ap.add_argument("--save", type=Path, help="write all results to this JSON file")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)

    if args.agent is None:  # agent mode answers by default (§75); retrieval-only runs stay model-free
        args.agent = args.answers
    questions = load_questions(args.questions, args.only)
    searcher = Searcher()
    from .facts import open_factbook
    book = open_factbook(args.facts)
    client = model = planner = None
    if args.answers or args.agent:
        from .llm import LLM_URL, explain, make_client, pick_model
        client = make_client()
        try:
            model = pick_model(client, args.think) if args.answers else None
            lookup_model = (pick_model(client, think=False)
                            if args.answers and args.fast_lookups and args.think is not True else None)
            planner = pick_model(client, think=False) if args.agent else None
        except Exception as e:  # report server problems once, not per question
            sys.exit(explain(e) or str(e))
        if model:
            log.info(f"answers from {model} at {LLM_URL}")
        if planner:
            log.info(f"agent searches planned by {planner}")

    knobs = {name: getattr(args, name) for name in ("pool", "vector_weight", "title_boost", "trivia_weight", "title_max_share", "spell_cutoff",
                                                    "rerank", "rerank_pool", "rerank_weight", "dedup", "part_title_weight")}
    knobs = {name: value for name, value in knobs.items() if value is not None}
    settings = {**TUNING, **knobs}
    rows = []
    started = time.time()
    progress = Progress(len(questions))
    for q in questions:
        # the same path as ask.py and the API (pipeline.py); retrieval is
        # scored on the full list, the model sees for_model's
        agent = {"client": client, "planner": planner, "options": args.agent_options} if args.agent else None
        results, trace = retrieve(q["question"], searcher, book, k=args.k, mode=args.mode, agent=agent, **knobs)
        history_on = searcher.query_plan(q["question"], spell_cutoff=knobs.get("spell_cutoff"))[2]
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "answerable": q.get("answerable", True), "history_on": history_on,
               # with their text, so judge.py and citecheck.py see what the model saw
               # without the index this run used (or after it was rebuilt)
               "retrieved": [{"id": r["id"], "title": r["title"], "kind": r["kind"], "sections": r["sections"],
                              "url": r["url"], "text": r["text"]}
                             for r in results]}
        if row["answerable"]:
            row.update(score_retrieval(q, results))
            row["history_ok"] = history_on == bool(q.get("history"))
        if trace is not None:
            row["agent_trace"] = trace
        if args.answers:
            try:
                answer_started = time.time()
                results, lookup = for_model(results, args.fast_lookups, args.think)
                row["lookup"] = lookup
                if lookup:  # retrieval was scored on the full list; the model and judge see this one
                    row["retrieved"] = [r for r in row["retrieved"] if r["id"] in {x["id"] for x in results}]
                row["answer"], row["budget_forced"] = ask_model(
                    q["question"], results, client, lookup_model if lookup else model,
                    False if lookup else args.think,
                    None if args.temperature == "model" else float(args.temperature), args.max_tokens, args.seed,
                    args.budget, lookup)
            except Exception as e:
                from .llm import explain
                message = explain(e)
                if message is None:
                    raise
                sys.exit(message)
            row["seconds"] = round(time.time() - answer_started, 1)  # model time for this answer
            row.update(score_answer(q, row["answer"]))
            row["signals"] = answer_signals(q["question"], results, row["answer"])
        rows.append(row)

        marks = []
        if row["answerable"]:
            marks.append(f"rank {row['rank'] or '-':>2}")
            marks.append(f"evidence {row['evidence']:>4.0%}")
            if not row["history_ok"]:
                marks.append("history " + ("on" if history_on else "off") + "!")
        if "facts" in row:
            marks.append(f"facts {row['facts']:>4.0%}")
        perfect = (not row["answerable"] or (row["page_hit"] and row["evidence"] == 1 and row["history_ok"])) \
            and row.get("facts", 1) == 1
        print(f"{progress.step()} {'ok ' if perfect else 'BAD'} {q['id']:<26} {'  '.join(marks)}", flush=True)
        if not perfect and row["answerable"] and row["missing_evidence"]:
            print(f"    missing evidence: {row['missing_evidence']}")
        if not perfect and row.get("missing_facts"):
            print(f"    answer lacks: {row['missing_facts']}")
        if not perfect and args.misses:
            for i, r in enumerate(row["retrieved"], 1):
                print(f"    {i}. {r['id']} [{r['kind']}]  {' | '.join(r['sections'])}")

    tuning = ", ".join(f"{name}={value}" for name, value in settings.items())
    index = run_index(searcher)
    print(f"\n{len(rows)} questions, mode {args.mode}, k={args.k}, {tuning}, {time.time() - started:.0f} s")
    print(f"index {index['index']} ({index['strategy']} chunks, build {index['build']}), questions {relative(args.questions)}\n")
    print(summarise(rows, args.answers))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({"mode": args.mode, "agent": args.agent,
                                         "agent_options": agent_settings(args), "k": args.k, "tuning": settings,
                                         "budget": args.budget, "fast_lookups": args.fast_lookups,
                                         "questions": relative(args.questions), **index, "rows": rows},
                                        ensure_ascii=False, indent=1), encoding="utf-8")
        log.info(f"saved results to {args.save}")


if __name__ == "__main__":
    main()
