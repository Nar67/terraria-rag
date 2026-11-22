import pytest

from search import normalize, titles_in_query, wants_history


@pytest.mark.parametrize("question, history", [
    ("When was the Zenith added?", True),
    ("What changed for the Eye of Cthulhu in 1.4.4?", True),
    ("Was the Night's Edge nerfed?", True),
    ("How do I summon the Eye of Cthulhu?", False),
    ("What does the Moon Lord drop?", False),
    # present tense describes what a thing does, not a past version
    ("What does the For the Worthy seed change?", False),
])
def test_wants_history(question, history):
    assert wants_history(question) is history


@pytest.mark.parametrize("query, titles, matched", [
    # only the longest matching title counts
    ("How do I summon the Eye of Cthulhu?", {"Eye of Cthulhu", "Eye", "Bosses"}, {"Eye of Cthulhu"}),
    # apostrophes and case don't matter
    ("what is the recipe for night's edge", {"Night's Edge", "Edge"}, {"Night's Edge"}),
    # whole words only: "Zenith" is not inside "Zenithal"
    ("What is a Zenithal sword?", {"Zenith"}, set()),
])
def test_titles_in_query(query, titles, matched):
    assert titles_in_query(query, titles) == matched


def test_normalize():
    assert normalize("Guide : Class setups (Pre-Hardmode)!") == "guide class setups pre hardmode"


def fake_searcher(texts):
    """A Searcher without an index: both rankings return the chunks in the given order."""
    from types import SimpleNamespace
    from search import Searcher
    s = Searcher.__new__(Searcher)
    ids = list(texts)
    s.vector_ranking = lambda query, n, history: ids[:n]
    s.bm25_ranking = lambda query, n, history: ids[:n]
    s.collection = SimpleNamespace(get=lambda ids, include: {
        "ids": ids, "documents": [texts[i] for i in ids],
        "metadatas": [{"title": i.split("#")[0], "sections": i, "kind": "content", "url": "u"} for i in ids]})
    s.title_share = lambda title: 1.0
    return s


def test_rerank_reorders_the_fused_candidates():
    texts = {"A#1": "about slimes", "B#1": "Plantera health 42000", "C#1": "Plantera drops"}
    s = fake_searcher(texts)
    # a fake cross-encoder: the more query words a chunk shares, the higher
    s._rerankers = {"fake": type("R", (), {"rerank": lambda self, q, docs: [
        sum(w in d.lower() for w in q.lower().split()) for d in docs]})()}
    fused = [r["id"] for r in s.search("plantera health", k=2, spell_cutoff=0)]
    reranked = s.search("plantera health", k=2, spell_cutoff=0, rerank="fake", rerank_pool=3)
    assert fused == ["A#1", "B#1"]                         # rerank off: fused order, unchanged
    assert [r["id"] for r in reranked] == ["B#1", "C#1"]   # rerank on: best matches of the pool
    assert reranked[0]["rerank"] == 2


def test_dedup_skips_copied_chunks():
    infobox = "Infobox: King Slime\n[Drops]\n- Royal Gel 100%\n- Slime Staff 3.33%\n- Ninja Hood 33%"
    texts = {"King Slime#1": "King Slime\n" + infobox,
             "Guide : King Slime strategies#1": "Guide : King Slime strategies\n" + infobox,  # transcluded copy
             "King Slime#2": "King Slime > Tips\nUse platforms to dodge its jumps."}
    s = fake_searcher(texts)
    plain = [r["id"] for r in s.search("king slime drops", k=2, spell_cutoff=0, dedup=0)]
    dedup = [r["id"] for r in s.search("king slime drops", k=2, spell_cutoff=0)]  # on by default
    assert plain == ["King Slime#1", "Guide : King Slime strategies#1"]
    assert dedup == ["King Slime#1", "King Slime#2"]  # the copy is skipped, the next chunk comes in
