from dashboard import compare_sources, link_citations, link_items, status_badge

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


def test_link_items_links_the_mentions_the_api_found():
    text = "Craft the Terra Blades [1] and True Night's Edge."
    items = [{"item": "Terra Blade", "start": 10, "end": 22}, {"item": "True Night's Edge", "start": 31, "end": 48}]
    assert link_citations(link_items(text, items), SOURCES) == (
        "Craft the [Terra Blades](?tree=Terra%20Blade) [[1]](https://w/King_Slime) and "
        "[True Night's Edge](?tree=True%20Night%27s%20Edge).")
    assert link_items("no items", []) == "no items"
