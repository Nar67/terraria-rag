from dashboard import compare_sources, link_citations, status_badge

SOURCES = [{"n": 1, "title": "King Slime", "section": "King Slime", "url": "https://w/King_Slime"},
           {"n": 2, "title": "Slime", "section": "Slime", "url": "https://w/Slime"}]


def test_link_citations():
    assert link_citations("Royal Gel [1][2], see [9].", SOURCES) == \
        "Royal Gel [[1]](https://w/King_Slime)[[2]](https://w/Slime), see [9]."   # unknown numbers stay as they are


def test_status_badge():
    assert status_badge("not_found") == ":red-badge[Not found in the wiki]"


def test_compare_sources_marks_shared_pages():
    other = [{"n": 1, "title": "Slime", "section": "Slime", "url": "u"}]
    rows = compare_sources(SOURCES, other)
    assert rows[0]["in both (hybrid)"] is False and rows[1]["in both (hybrid)"] is True
    assert rows[0]["dense-only"] == "Slime" and rows[0]["in both (dense)"] is True
    assert rows[1]["dense-only"] == ""
