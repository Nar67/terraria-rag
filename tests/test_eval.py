import pytest

from terraria_rag.eval import fact_found, hits_target, score_answer, score_retrieval

QUESTION = {
    "pages": ["Guide:Class setups"],
    "targets": [{"page": "Guide:Class setups", "section": "Pre- Wall of Flesh"}, {"page": "Star Cannon"}],
    "evidence": ["Star Cannon, Phoenix Blaster|by far the best pre-Hardmode ranged weapon"],
}


def result(title, section, text=""):
    return {"title": title, "sections": [f"{title} > {section}"], "text": text}


@pytest.mark.parametrize("chunk, hit", [
    (result("Guide : Class setups", "Pre- Wall of Flesh"), True),     # right page and section
    (result("Guide : Class setups", "Pre- Lunatic Cultist"), False),  # right page, wrong section
    (result("Star Cannon", "Notes"), True),                           # target without a section: any section
    (result("Hardmode", "Tips"), False),
])
def test_hits_target(chunk, hit):
    assert hits_target(chunk, QUESTION) is hit


def test_score_retrieval_rank_and_evidence():
    results = [
        result("Hardmode", "Tips", "Nothing useful here."),
        result("Guide : Class setups", "Pre- Wall of Flesh", "Best\nStar Cannon, Phoenix Blaster, Quad-Barrel Shotgun"),
    ]
    score = score_retrieval(QUESTION, results)
    assert score["rank"] == 2 and score["page_hit"]
    assert score["evidence"] == 1.0  # the first alternative of the "a|b" evidence item matched
    assert score["precision"] == 0.5  # one of the two chunks holds evidence


def test_context_precision_skips_fact_sources():
    facts = {**result("Star Cannon", "drops", "Star Cannon, Phoenix Blaster"), "kind": "facts"}
    chunks = [result("Hardmode", "Tips", "Nothing useful here."), result("Hardmode", "Tips", "Still nothing.")]
    score = score_retrieval(QUESTION, [facts] + chunks)
    assert score["evidence"] == 1.0 and score["precision"] == 0.0


@pytest.mark.parametrize("fact, answer, found", [
    ("Pickaxe Axe|Drax", "You need a Drax or better.", True),
    ("200%", "It needs 200% pickaxe power.", True),
    ("Witch Doctor", "The Merchant moves in.", False),
    # formatting differences (E.15, §70)
    ("Key of Light", "Use **Keys of Light** to spawn one.", True),  # plural
    ("Soul of Light", "6 Souls of Light", True),
    ("Tinkerer's Workshop", "at a Tinkerer’s Workshop", True),  # curly apostrophe
    ("42000", "It has 42,000 health.", True),  # thousands separator
    ("3,640", "3640 health in Expert", True),
    ("200%", "200 % pickaxe power", True),
    ("12", "Solar Fragment ×12", True),
    ("night", "use it at nighttime", True),  # words still match inside words
    # numbers must be whole
    ("5", "It needs 15 blocks.", False),
    ("100", "costs 1000 coins", False),
    ("1.4", "added in 1.4.4", False),
    ("190", "Damage: 190.", True),
])
def test_fact_found(fact, answer, found):
    assert fact_found(fact, answer) is found


def test_progress_prefix():
    from terraria_rag.config import Progress
    p = Progress(4)
    clock = iter([60, 120, 180, 240])  # one item per minute
    p.started, p._time = 0, lambda: next(clock)
    first, second = p.step(), p.step()
    assert first.startswith("[1/4  25%") and first.endswith("~3 min left]")
    assert second.startswith("[2/4  50%") and second.endswith("~2 min left]")
    p.step()
    assert p.step().endswith("done]")


PLANTERA = {"answer": ["42000|42,000"], "wrong": [r"21,?000\W{0,6}(hp\W{0,4})?(health\W{0,4})?(in|for)?\W{0,4}single"]}


@pytest.mark.parametrize("answer, facts", [
    ("Plantera has 42,000 health in Expert Mode [1].", 1.0),
    # the expected number is there, but the a/b infobox value read as single / multiplayer (§46)
    ("Plantera has a Max Life of **21,000** in single-player and **42,000** in multiplayer [6].", 0.0),
    ("Plantera has 42,000 health; her second form starts at 21,000 [1].", 1.0),
])
def test_score_answer_wrong_facts(answer, facts):
    assert score_answer(PLANTERA, answer)["facts"] == facts
