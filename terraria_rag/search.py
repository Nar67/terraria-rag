#!/usr/bin/env python3
"""Search the wiki chunks: vector search, BM25 keyword search, or both merged.

Usage:
    uv run rag search "how do I summon the Eye of Cthulhu"
    uv run rag search "Zenith recipe" -k 5 --full     # print whole chunks
    uv run rag search "when was Zenith added" --mode vector
    uv run rag search "what changed in 1.4.4"         # History chunks included

Needs the indexes built by index.py.

- Vector search embeds the question with bge-small-en-v1.5, with the
  instruction prefix bge expects on queries (chunks are embedded without it),
  and finds the chunks whose vectors are closest by cosine similarity.
- BM25 scores chunks by the question's words (stemmed, stopwords removed).
  It catches exact names like "Suspicious Looking Eye" that vectors can blur.
- Hybrid (the default) merges both rankings with reciprocal rank fusion:
  a chunk scores sum(1 / (60 + rank)) over the lists it appears in.
- Chunks tagged "history" (per-version changelogs) are left out unless the
  question looks like it is about versions or changes, or --history is given.
"""
import argparse
import difflib
import json
import logging
import re
import sys
from typing import Any

import bm25s
import chromadb
import numpy as np
import Stemmer
from chromadb.config import Settings
from fastembed import TextEmbedding

from .config import (
    BM25_DIR,
    BM25_META,
    CHROMA_DIR,
    COLLECTION,
    EMBED_MODEL,
    QUERY_PREFIX,
    add_logging_args,
    setup_logging,
)

log = logging.getLogger("rag.search")

RRF_K = 60  # the usual constant; larger values flatten the gap between ranks

# Search tuning, chosen with eval.py on eval/questions.jsonl (2026-11-14):
# hybrid k=8 went from 93% to 100% of questions with all evidence retrieved
# and MRR 0.69 -> 0.83. Trivia down-weighting made no difference, so it is off.
TUNING = {"pool": 100, "vector_weight": 2.0, "title_boost": 0.5, "trivia_weight": 1.0,
          "title_max_share": 0.10, "spell_cutoff": 0.85,
          # skip chunks that copy one already picked (transcluded infoboxes,
          # shared sections); 0 = off (DEVLOG §53)
          "dedup": 0.9,
          # score factor for pages named only as part of a longer title in
          # the question ("Wizard" in "Rune Wizard"); 1 = off (DEVLOG §56)
          "part_title_weight": 0.5}

# Questions about versions or changes are the ones History chunks can answer.
HISTORY_WORDS = re.compile(
    r"\b(\d+\.\d+(\.\d+)*|history|patch(es)?|updates?|versions?|changed|"
    r"added|introduced|removed|nerf(ed)?|buff(ed)?|previously|used to|when was|when were)\b",
    re.I,
)


def normalize(text):
    """Lower case, letters and digits only: "Night's Edge" -> "night s edge"."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def titles_in_query(query, titles):
    """The titles that appear as whole words in the query, longest only.

    For "how do I summon the Eye of Cthulhu" both "Eye of Cthulhu" and the
    disambiguation page "Eye" appear; only the longer one counts."""
    q = f" {normalize(query)} "
    found = [t for t in titles if normalize(t) and f" {normalize(t)} " in q]
    return {t for t in found
            if not any(o != t and f" {normalize(t)} " in f" {normalize(o)} " for o in found)}


def part_titles(query, titles):
    """Titles in the query only as part of a longer title there: "Wizard" in
    "Where can I find the Rune Wizard?". Their pages are about something else
    (the Wizard NPC, not the Rune Wizard enemy) and confuse answers (§56)."""
    q = f" {normalize(query)} "
    found = [t for t in titles if normalize(t) and f" {normalize(t)} " in q]

    def core(t):  # "The Eye of Cthulhu" is no longer a name than "Eye of Cthulhu"
        return re.sub(r"^(the|a|an) ", "", normalize(t))
    def related(t, o):  # "Plantera's Bulb" belongs to Plantera: her page is about it
        return core(o).startswith(core(t) + " s ")
    return {t for t in found
            if any(core(o) != core(t) and f" {core(t)} " in f" {core(o)} " and not related(t, o) for o in found)}


def shingles(text, n=5):
    """Word 5-grams of a chunk's body (its first line, the section path that
    names the page, left out), for spotting copied text."""
    body = text.split("\n", 1)[1] if "\n" in text else text
    words = re.findall(r"[a-z0-9]+", body.lower())
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def is_copy(a, b, threshold):
    """Whether one chunk's 5-grams are (almost) all in the other: a copied
    infobox or section (DEVLOG §53), not just a similar-looking table."""
    return len(a & b) >= threshold * max(1, min(len(a), len(b)))


def wants_history(query):
    return bool(HISTORY_WORDS.search(query))


def bm25_tokenize(texts):
    return bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False)


def open_collection(create=False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    if create:
        return client.get_or_create_collection(
            COLLECTION, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )
    return client.get_collection(COLLECTION, embedding_function=None)


class Searcher:
    def __init__(self):
        if not (CHROMA_DIR.exists() and BM25_META.exists()):
            sys.exit("no index found; run: uv run rag index")
        self.collection = open_collection()
        meta = json.loads(BM25_META.read_text())
        vec_meta = self.collection.metadata or {}
        # Vectors from another model live in a different space: searching them
        # with this model's query vectors would return nonsense, so refuse.
        built_with = vec_meta.get("model")
        if built_with and built_with != EMBED_MODEL:
            sys.exit(f"the index was built with {built_with}, config says {EMBED_MODEL}; run: uv run rag index")
        if not vec_meta.get("build") or vec_meta.get("build") != meta.get("build"):
            log.warning("the vector and keyword indexes come from different builds "
                        "(index.py was interrupted?); results may miss chunks. Run: uv run rag index")
        self.model = TextEmbedding(EMBED_MODEL)
        self.bm25 = bm25s.BM25.load(str(BM25_DIR))
        self.bm25_ids = meta["ids"]
        self.content_mask = np.array([k == "content" for k in meta["kinds"]], dtype=float)
        self._share = {}  # title -> share of chunks with its rarest word
        # Words of page titles, for spelling correction ("zenit" -> "zenith").
        titles = {cid.rsplit("#", 1)[0] for cid in self.bm25_ids}
        self.title_words = sorted({w for t in titles for w in normalize(t).split() if len(w) >= 4})
        self.title_word_set = set(self.title_words)

    def correct_spelling(self, query, cutoff):
        """Replace words the wiki never uses with the closest page-title word.

        Only words unknown to the whole corpus are touched (checked against
        the BM25 vocabulary, after stemming), so real words like "best" or
        "armor" never change; "zenit" -> "zenith", "plantra" -> "plantera".
        Returns the corrected query and the replacements made."""
        fixes = {}
        for word in set(re.findall(r"[A-Za-z]{4,}", query)):
            tokens = bm25_tokenize([word])
            known = {w for w in tokens.vocab if w in self.bm25.vocab_dict}
            if not tokens.vocab or known:  # a stopword, or a word the wiki uses
                continue
            low = word.lower()
            close = difflib.get_close_matches(low, self.title_words, n=1, cutoff=cutoff)
            if not close:  # two swapped letters score below the cutoff: "zeinth" -> "zenith"
                swaps = (low[:i] + low[i + 1] + low[i] + low[i + 2:] for i in range(len(low) - 1))
                close = [w for w in swaps if w in self.title_word_set][:1]
            if close:
                fixes[word] = close[0]
        for wrong, right in fixes.items():
            query = re.sub(rf"\b{re.escape(wrong)}\b", right, query)
        return query, fixes

    def all_titles(self):
        """Every page title in the index (from the chunk ids)."""
        if not hasattr(self, "_titles"):
            self._titles = {cid.rsplit("#", 1)[0] for cid in self.bm25_ids}
        return self._titles

    def title_share(self, title):
        """Share of chunks containing the title's rarest word (BM25 index statistics)."""
        if title not in self._share:
            tokens = bm25_tokenize([title])
            words = {i: w for w, i in tokens.vocab.items()}
            ids = [self.bm25.vocab_dict[words[i]] for i in tokens.ids[0] if words[i] in self.bm25.vocab_dict]
            indptr = self.bm25.scores["indptr"]
            df = min((int(indptr[i + 1] - indptr[i]) for i in ids), default=0)
            self._share[title] = df / self.bm25.scores["num_docs"]
        return self._share[title]

    def query_plan(self, query, history=None, spell_cutoff=None):
        """(query, fixes, include_history): the query search() really runs,
        after spelling correction, the corrections made, and whether History
        chunks are searched (from the corrected query unless `history` says)."""
        spell_cutoff = TUNING["spell_cutoff"] if spell_cutoff is None else spell_cutoff
        fixes = {}
        if spell_cutoff:
            query, fixes = self.correct_spelling(query, spell_cutoff)
        return query, fixes, wants_history(query) if history is None else history

    def vector_ranking(self, query, n, include_history):
        vec = next(iter(self.model.embed([QUERY_PREFIX + query]))).tolist()
        where = None if include_history else {"kind": "content"}
        res = self.collection.query(query_embeddings=[vec], n_results=n, where=where, include=[])
        return res["ids"][0]

    def bm25_ranking(self, query, n, include_history):
        tokens = bm25_tokenize([query])
        if not tokens.vocab:  # nothing but stopwords
            return []
        mask = None if include_history else self.content_mask
        n = min(n, len(self.bm25_ids))  # bm25s refuses a k larger than the corpus
        docs, scores = self.bm25.retrieve(tokens, k=n, show_progress=False, weight_mask=mask)
        return [self.bm25_ids[d] for d, s in zip(docs[0], scores[0], strict=True) if s > 0]

    def reranker(self, name):
        """A cross-encoder (fastembed, ONNX on the CPU), loaded on first use."""
        if not hasattr(self, "_rerankers"):
            self._rerankers: dict[str, Any] = {}
        if name not in self._rerankers:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._rerankers[name] = TextCrossEncoder(name)
        return self._rerankers[name]

    def search(self, query, k=8, mode="hybrid", history=None, pool=None,
               vector_weight=None, title_boost=None, trivia_weight=None, title_max_share=None,
               spell_cutoff=None, rerank=None, rerank_pool=20, rerank_weight=None, dedup=None,
               part_title_weight=None):
        """Top k chunks for a query, best first.

        history: True/False to include History chunks or not, None to decide
        from the question. The tuning knobs default to the TUNING values:
        pool           how deep each ranking goes before merging
        vector_weight  weight of the vector ranking in the merge (BM25 has 1)
        title_boost    extra score, in "ranked first" units, for chunks of a
                       page whose title is in the question
        trivia_weight  score factor for chunks that are only Trivia
        title_max_share  no title boost for generic titles: those whose
                       rarest word is in more than this share of all chunks
                       ("Hardmode" is in 23%, "Zenith" in 2%)
        spell_cutoff   similarity (0-1) needed to correct an unknown word to a
                       page-title word; 0 turns spelling correction off
        rerank         a cross-encoder model name (fastembed): re-scores the
                       top rerank_pool fused candidates against the query and
                       keeps the best k (DEVLOG §52); None = fused order
        rerank_weight  None = the reranker's order alone (§52); a number =
                       blend it with the fused order instead, by reciprocal
                       rank: 1/(RRF_K + fused rank) + rerank_weight/(RRF_K +
                       rerank rank), so the title boost and the wiki tables
                       the fused order favours still count (§89)
        part_title_weight  score factor for pages named in the query only as
                       part of a longer title ("Wizard" in "Rune Wizard")
        dedup          skip a chunk whose text is a copy (this share of its
                       word 5-grams) of one already picked, and take the next
                       candidate instead (DEVLOG §53); 0 = off
        """
        pool = TUNING["pool"] if pool is None else pool
        vector_weight = TUNING["vector_weight"] if vector_weight is None else vector_weight
        title_boost = TUNING["title_boost"] if title_boost is None else title_boost
        trivia_weight = TUNING["trivia_weight"] if trivia_weight is None else trivia_weight
        title_max_share = TUNING["title_max_share"] if title_max_share is None else title_max_share
        dedup = TUNING["dedup"] if dedup is None else dedup
        part_title_weight = TUNING["part_title_weight"] if part_title_weight is None else part_title_weight
        query, fixes, include_history = self.query_plan(query, history, spell_cutoff)
        if fixes:
            log.info("spelling: " + ", ".join(f"{a} -> {b}" for a, b in fixes.items()))
        rankings = {}
        if mode in ("hybrid", "vector"):
            rankings["vector"] = self.vector_ranking(query, pool, include_history)
        if mode in ("hybrid", "bm25"):
            rankings["bm25"] = self.bm25_ranking(query, pool, include_history)
        weights = {"vector": vector_weight, "bm25": 1.0}

        scores: dict[str, float] = {}
        ranks: dict[str, Any] = {}
        for name, ids in rankings.items():
            for rank, cid in enumerate(ids, 1):
                scores[cid] = scores.get(cid, 0.0) + weights[name] / (RRF_K + rank)
                ranks.setdefault(cid, {})[name] = rank
        if not scores:
            return []

        # Metadata for every candidate: the adjustments need titles and sections.
        got = self.collection.get(ids=list(scores), include=["documents", "metadatas"])
        by_id = {cid: (doc, meta) for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"], strict=True)}
        scores = {cid: s for cid, s in scores.items() if cid in by_id}  # skip ids missing from the vector store
        if title_boost:
            boosted = titles_in_query(query, {by_id[cid][1]["title"] for cid in scores})
            boosted = {t for t in boosted if self.title_share(t) <= title_max_share}
            for cid in scores:
                if by_id[cid][1]["title"] in boosted:
                    scores[cid] += title_boost / (RRF_K + 1)
        if part_title_weight != 1.0:
            # candidates' titles plus every title that contains one of them, so
            # "Wizard" is seen as part of "Rune Wizard" even when no Rune
            # Wizard chunk is among the candidates
            titles = {by_id[cid][1]["title"] for cid in scores}
            parts = part_titles(query, titles | {t for t in self.all_titles() if any(f" {normalize(c)} " in f" {normalize(t)} " for c in titles)})
            for cid in scores:
                if by_id[cid][1]["title"] in parts:
                    scores[cid] *= part_title_weight
        if trivia_weight != 1.0:
            for cid in scores:
                sections = by_id[cid][1]["sections"].split(" | ")
                if all(sec.rsplit(" > ", 1)[-1] == "Trivia" for sec in sections):
                    scores[cid] *= trivia_weight

        order = sorted(scores, key=lambda c: scores[c], reverse=True)
        rerank_scores = {}
        if rerank:
            candidates = order[:max(rerank_pool, k)]
            rerank_scores = dict(zip(candidates, self.reranker(rerank).rerank(query, [by_id[c][0] for c in candidates]), strict=True))
            by_rerank = sorted(candidates, key=lambda c: rerank_scores[c], reverse=True)
            if rerank_weight is not None:
                rerank_rank = {cid: rank for rank, cid in enumerate(by_rerank, 1)}
                blend = {cid: 1 / (RRF_K + rank) + rerank_weight / (RRF_K + rerank_rank[cid])
                         for rank, cid in enumerate(candidates, 1)}
                by_rerank = sorted(candidates, key=lambda c: blend[c], reverse=True)
            # the rest of the fused order after them, so dedup can still fill k
            order = by_rerank + order[len(candidates):]
        if dedup:
            picked: list[Any] = []
            kept: list[Any] = []
            for cid in order:
                grams = shingles(by_id[cid][0])
                if not any(is_copy(grams, g, dedup) for g in picked):
                    picked.append(grams)
                    kept.append(cid)
                if len(kept) == k:
                    break
            order = kept
        results = []
        for cid in order[:k]:
            doc, meta = by_id[cid]
            results.append({
                "id": cid,
                "title": meta["title"],
                "sections": meta["sections"].split(" | "),
                "kind": meta["kind"],
                "url": meta["url"],
                "score": scores[cid],
                "ranks": ranks[cid],
                **({"rerank": float(rerank_scores[cid])} if cid in rerank_scores else {}),
                "text": doc,
            })
        return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="+")
    ap.add_argument("-k", type=int, default=8, help="number of results (default 8)")
    ap.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--history", dest="history", action="store_true", default=None,
                       help="always include History chunks")
    group.add_argument("--no-history", dest="history", action="store_false",
                       help="never include History chunks")
    ap.add_argument("--full", action="store_true", help="print whole chunks, not the first lines")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)

    query = " ".join(args.query)
    searcher = Searcher()
    include = wants_history(query) if args.history is None else args.history
    print(f"query: {query!r}  mode: {args.mode}  history chunks: {'included' if include else 'left out'}\n")
    for i, r in enumerate(searcher.search(query, k=args.k, mode=args.mode, history=args.history), 1):
        ranks = ", ".join(f"{name} #{rank}" for name, rank in r["ranks"].items())
        print(f"{i}. {r['id']}  [{r['kind']}]  score {r['score']:.4f}  ({ranks})")
        print(f"   {' | '.join(r['sections'])}")
        print(f"   {r['url']}")
        lines = r["text"].splitlines()[1:]  # the first line repeats the section path
        shown = lines if args.full else lines[:4]
        for line in shown:
            print(f"   > {line[:200]}")
        if len(shown) < len(lines):
            print(f"   > … ({len(lines) - len(shown)} more lines)")
        print()


if __name__ == "__main__":
    main()
