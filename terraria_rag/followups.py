"""Follow-up questions to offer under an answer (DEVLOG §113).

One short model call after the answer is written: the model sees the
question, the answer and the titles of the wiki pages it came from, and
suggests up to three questions a player might ask next, about things the
answer or its sources name. Only the web app's suggestions depend on it: the
answer itself, and so the eval, are unchanged.

The reply is plain text, one question per line, not JSON: OVH's
qwen3.6-35b-a3b ignored the JSON schema and wrote notes and code fences into
11% of its suggestions; lines are checked one by one instead (§113).
Failures never reach the user: any error or unusable reply gives no
suggestions (logged as a warning).
"""
import logging
import re

from . import obs
from .llm import request_options

log = logging.getLogger("rag.followups")

N = 3
MAX_CHARS = 100
MAX_TOKENS = 256
TIMEOUT_S = 30

PROMPT = """You suggest follow-up questions for a Terraria wiki assistant.

Given a player's question, the answer they got and the wiki pages it came from,
write up to 3 questions the same player would plausibly ask next.

Rules:
- Each question is about one specific thing the answer or the pages name: an
  item, boss, NPC, enemy, biome, event or crafting station.
- Each can be answered from the Terraria Wiki.
- Don't ask what the answer already says, and don't repeat the question.
- Don't ask for the "best" anything: the wiki rarely ranks things.
- Write like a player: short and plain, at most 12 words, ending with "?".
- Make the questions different from each other (for example: where to get an
  ingredient, what something leads to, how to beat or find something).
- If nothing sensible follows, write fewer questions or none.

Reply with only the questions, one per line, with no numbering and nothing else."""


def _user_message(question, answer, results):
    pages = list(dict.fromkeys(r["sections"][-1] for r in results))  # "Page > Section" paths
    text = re.sub(r"\s*\[\d+\]", "", answer).strip()
    return (f"Question: {question}\n\nAnswer:\n{text}\n\nWiki pages used:\n"
            + "\n".join(f"- {p}" for p in pages[:10]))


# A line without "?" still counts when it starts like a question: the model
# copies a lowercase, unpunctuated question's style ("where to find lenses").
QUESTION_START = re.compile(r"^(?:how|what|where|when|which|who|whom|whose|why|can|could|do|does|did|is|are|"
                            r"was|were|should|will|would)\b", re.I)


def clean(lines, asked):
    """Up to N usable questions from the reply's lines: a line counts only if
    it is a question (ends with '?' or starts with a question word; at least 3
    words; no code or markup characters), short, not the question itself, and
    not a duplicate. Returned with a capital first letter and a '?'."""
    seen = {asked.strip().lower().rstrip("?").strip()}
    out = []
    for q in lines:
        q = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", q).strip().strip('"').strip()
        if not q.endswith("?"):
            if not QUESTION_START.match(q):
                continue
            q = q.rstrip(".!") + "?"
        q = q[0].upper() + q[1:]
        key = q.lower().rstrip("?").strip()
        if (len(re.findall(r"[A-Za-z']+", q)) < 3 or re.search(r"[{}\[\]`<>|]", q)
                or len(q) > MAX_CHARS or key in seen):
            continue
        seen.add(key)
        out.append(q)
    return out[:N]


# "How do I craft X?" about something with no recipe is a false premise: the
# answer would be "the wiki doesn't cover a recipe" (5 of 8 "not found" in
# §113's sample). Asked as "How do I get X?" instead. Sets and groups ("Fossil
# armor") have no recipe under that name, so they are left alone.
CRAFT_QUESTION = re.compile(r"^(how (?:do|can) i|how to) craft (a |an |the |some )?(.+?)\?$", re.I)
GROUP = re.compile(r"\b(?:armou?r|sets?|gear|items?|weapons?|tools?|accessor(?:y|ies)|stuff)\b", re.I)


def crafted_names(recipes):
    """Lowercase names of the items that have a real crafting recipe (trees.load_recipes)."""
    from .trees import NOT_CRAFTING
    return {name.lower() for name, rs in recipes.items() if any(r.get("station") not in NOT_CRAFTING for r in rs)}


def fix_craft(question, crafted):
    """'How do I craft X?' -> 'How do I get X?' when X has no crafting recipe."""
    m = CRAFT_QUESTION.match(question)
    if not m or GROUP.search(m[3]) or re.search(r"\b(?:into|from|with|using|without|for|at|in)\b", m[3], re.I):
        return question  # a set or group, or more than an item name ("the Pwnhammer into ...")
    item = m[3].lower().replace("\u2019", "'").replace("\u2018", "'")  # models write curly apostrophes
    if item in crafted or item.rstrip("s") in crafted or item + "s" in crafted:
        return question
    return f"{m[1]} get {m[2] or ''}{m[3]}?"


def suggest(client, model, question, answer, results, crafted=None):
    """Up to N follow-up questions ([] on any problem). No reasoning, temperature 0.
    crafted: names from crafted_names, to fix craft questions about uncraftable things."""
    if not answer.strip() or not results:
        return []
    token = obs.call_kind.set("followups")
    try:
        # per-request timeout (with_options would make a new, unmetered client)
        reply = client.chat.completions.create(
            model=model, max_tokens=MAX_TOKENS, timeout=TIMEOUT_S,
            messages=[{"role": "system", "content": PROMPT},
                      {"role": "user", "content": _user_message(question, answer, results)}],
            **request_options(False, temperature=0))
        choice = reply.choices[0]
        lines = (choice.message.content or "").splitlines()
        if choice.finish_reason == "length":  # cut off: the last line may be half a question
            log.warning("follow-ups: reply cut off")
            lines = lines[:-1]
        questions = clean(lines, question)
        if crafted:
            questions = clean([fix_craft(q, crafted) for q in questions], question)
        return questions
    except Exception as e:  # noqa: BLE001  (suggestions are optional: never fail the answer)
        log.warning(f"follow-ups failed: {type(e).__name__}: {e}")
        return []
    finally:
        obs.call_kind.reset(token)
