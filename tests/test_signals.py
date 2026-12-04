import pytest

from terraria_rag.signals import answer_signals, closest_pages, status


@pytest.mark.parametrize("answer, expected", [
    ("Use a Suspicious Looking Eye at night [1]. It spawns at 7:30 PM [2].", "answered"),
    ("The provided wiki excerpts don't cover Minecraft or the Ender Dragon.", "not_found"),
    # refuses, cites nothing
    ("There is no information about the Crystal Dragon in these sources, so I can't say.", "not_found"),
    # answers, then says one part isn't there
    ("Plantera has 42,000 health in Expert Mode [1]. The excerpts don't mention her multiplayer health in 1.4.5.",
     "partial"),
])
def test_status(answer, expected):
    assert status(answer) == expected


def test_answer_signals_and_closest_pages():
    results = [{"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "url": "u1"},
               {"id": "King Slime#1", "kind": "content", "title": "King Slime", "url": "u1"},
               {"id": "Slime#1", "kind": "content", "title": "Slime", "url": "u2"}]
    sig = answer_signals("What does King Slime drop?", results,
                         "King Slime drops the Royal Gel in Expert Mode [1].\nIt also drops the Slime Staff sometimes [2].")
    assert sig == {"status": "answered", "title_named": True, "fact_sources": ["drops"],
                   "citation_coverage": 1.0, "cited": [1, 2]}
    assert closest_pages(results) == [{"title": "King Slime", "url": "u1"}, {"title": "Slime", "url": "u2"}]
