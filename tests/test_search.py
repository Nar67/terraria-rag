import pytest

from terraria_rag.search import normalize, titles_in_query, wants_history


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

    from terraria_rag.search import Searcher
    s = Searcher.__new__(Searcher)
    ids = list(texts)
    s.vector_ranking = lambda query, n, history: ids[:n]
    s.bm25_ranking = lambda query, n, history: ids[:n]
    s.collection = SimpleNamespace(get=lambda ids, include: {
        "ids": ids, "documents": [texts[i] for i in ids],
        "metadatas": [{"title": i.split("#")[0], "sections": i, "kind": "content", "url": "u"} for i in ids]})
    s.title_share = lambda title: 1.0
    s.bm25_ids = ids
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


def test_rerank_weight_blends_reranker_and_fused_order():
    texts = {"A#1": "about slimes", "B#1": "Plantera health 42000", "C#1": "Plantera drops"}
    s = fake_searcher(texts)
    s._rerankers = {"fake": type("R", (), {"rerank": lambda self, q, docs: [
        sum(w in d.lower() for w in q.lower().split()) for d in docs]})()}
    # fused A, B, C; reranker B, C, A
    def top(weight):
        return [r["id"] for r in s.search("plantera health", k=3, spell_cutoff=0, rerank="fake", rerank_pool=3, rerank_weight=weight)]
    assert top(0) == ["A#1", "B#1", "C#1"]      # weight 0: fused order
    assert top(10) == ["B#1", "C#1", "A#1"]     # heavy weight: reranker order
    assert top(1) == ["B#1", "A#1", "C#1"]      # equal: B (2nd + 1st) beats A (1st + 3rd) beats C (3rd + 2nd)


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


def test_part_titles():
    from terraria_rag.search import part_titles
    titles = {"Wizard", "Rune Wizard", "Tim", "Eye", "Eye of Cthulhu"}
    assert part_titles("Where can I find the Rune Wizard?", titles) == {"Wizard"}
    assert part_titles("How do I summon the Eye of Cthulhu?", titles) == {"Eye"}
    assert part_titles("When does the Wizard move in?", titles) == set()   # asked for itself: not demoted
    # an article doesn't make a longer name: the boss page isn't "part of" the yoyo's
    assert part_titles("What changed for the Eye of Cthulhu?", titles | {"The Eye of Cthulhu"}) == {"Eye"}
    # a possessive names the owner: Plantera's page is about her bulb
    assert part_titles("Why does no Plantera's Bulb spawn?", {"Plantera", "Plantera's Bulb"}) == set()


def test_pages_named_only_as_part_of_the_asked_title_are_demoted():
    texts = {"Wizard#1": "Wizard\nThe Wizard is found in the Dungeon until Plantera.",
             "Rune Wizard#1": "Rune Wizard\nThe Rune Wizard spawns in the Cavern layer.",
             "Rune Wizard#2": "Rune Wizard > Tips\nUse long-range weapons."}
    s = fake_searcher(texts)
    plain = [r["id"] for r in s.search("where is the rune wizard", k=2, spell_cutoff=0, part_title_weight=1)]
    demoted = [r["id"] for r in s.search("where is the rune wizard", k=2, spell_cutoff=0)]
    assert plain[0] == "Wizard#1"            # ranked first by both rankings in the fake
    assert "Wizard#1" not in demoted         # default 0.5: the Rune Wizard pages win


def test_spelling_fixes_unknown_words_including_swapped_letters():
    from types import SimpleNamespace

    from terraria_rag.search import Searcher, bm25_tokenize
    s = Searcher.__new__(Searcher)
    s.title_words = ["plantera", "zenith"]
    s.title_word_set = set(s.title_words)
    known = bm25_tokenize(["recipe sword zenith plantera"]).vocab  # words the wiki uses
    s.bm25 = SimpleNamespace(vocab_dict=dict(known))
    # close enough for difflib
    assert s.correct_spelling("zenit sword recipe", 0.85) == ("zenith sword recipe", {"zenit": "zenith"})
    # two swapped letters score below the cutoff; the swap check catches them
    assert s.correct_spelling("zeinth recipe", 0.85) == ("zenith recipe", {"zeinth": "zenith"})
    # known words are never touched, even one swap away from a title word
    assert s.correct_spelling("sword recipe", 0.85) == ("sword recipe", {})
