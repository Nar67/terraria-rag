"""Honest support signals for an answer, and its status (DEVLOG §57).

No made-up confidence percentage: on 131 answerable questions no cheap signal
predicted a good answer well (top-chunk similarity AUC 0.42, citation coverage
0.50, vector/BM25 agreement 0.51; a page title named in the question 0.67, a
fact source 0.60), because retrieval finds the material 98 % of the time and
the remaining errors happen while writing. So the answer gets a transparent
breakdown instead:

- status: "answered", "partial" (says some part isn't in the excerpts) or
  "not_found" (the model says the excerpts don't cover the question)
- title_named: a page title appears in the question (the best single signal)
- fact_sources: kinds of resolved fact sources used (drops, stats, ...)
- citation_coverage: share of the answer's sentences that cite a source
- cited: the source numbers cited
"""
import re

from .search import titles_in_query

# The answer says the excerpts don't have it ("the provided wiki excerpts do not
# cover...", "no information about...").
REFUSAL = re.compile(r"(don't|do not|doesn't|does not)\s+(cover|contain|mention|include)|not covered|no information", re.I)


def sentences(answer):
    """The answer's sentences and list items with some words in them."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [p for p in parts if len(re.findall(r"[A-Za-z]{3,}", p)) >= 4 and not p.strip().startswith("#")]


def cited_numbers(answer, count):
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in nums if 1 <= n <= count)


def status(answer):
    """not_found: the answer opens by saying the excerpts don't cover it, or
    refuses without citing anything; partial: it answers but says some part
    isn't covered; answered: neither."""
    parts = sentences(answer)
    if not REFUSAL.search(answer):
        return "answered"
    opens_with_refusal = bool(parts) and bool(REFUSAL.search(parts[0]))
    cites = bool(re.search(r"\[\d+\]", answer))
    if opens_with_refusal or not cites:
        return "not_found"
    return "partial"


def answer_signals(question, results, answer):
    parts = sentences(answer)
    return {
        "status": status(answer),
        "title_named": bool(titles_in_query(question, {r["title"] for r in results})),
        "fact_sources": sorted({r["id"].split(":")[1] for r in results if r["kind"] == "facts"}),
        "citation_coverage": round(sum(bool(re.search(r"\[\d+\]", p)) for p in parts) / len(parts), 2) if parts else 0.0,
        "cited": cited_numbers(answer, len(results)),
    }


def closest_pages(results, n=5):
    """For a "not found" answer: the distinct pages the search came closest
    with, to check by hand."""
    seen, pages = set(), []
    for r in results:
        if r["title"] not in seen:
            seen.add(r["title"])
            pages.append({"title": r["title"], "url": r["url"]})
    return pages[:n]
