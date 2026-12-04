"""Chunking rules. Uses the real bge tokenizer (downloaded once, then cached)."""
import pytest

from terraria_rag.chunk import chunk_id, chunk_page, ntok

LIMIT = 512


@pytest.fixture
def chunks(tmp_path):
    """Chunks of a made-up page: an intro, a section far over the limit that
    holds a long table, and a History section."""
    rows = "\n".join(f"Item {i} | Wood ×{i}, Gel ×{i % 7 + 1} | Work Bench" for i in range(120))
    notes = "\n".join(f"- Note number {i} about how this item behaves in Expert Mode." for i in range(60))
    page = tmp_path / "Test_Item.md"
    page.write_text(
        "# Test Item\n\nSource: https://terraria.wiki.gg/wiki/Test_Item\nLicense: CC BY-NC-SA 4.0\n\n"
        "The Test Item is a made-up item.\n\n"
        f"## Crafting\n\nResult | Ingredients | Crafting station\n{rows}\n\n"
        f"## Notes\n\n{notes}\n\n"
        "## History\n\n- Desktop 1.4.4: Introduced.\n",
        encoding="utf-8")
    return chunk_page(page, LIMIT, 100)


def test_no_chunk_over_the_limit(chunks):
    assert len(chunks) > 3  # the page really was split
    assert all(ntok(c["text"]) <= LIMIT for c in chunks)


def test_every_chunk_starts_with_its_context_path(chunks):
    for c in chunks:
        assert c["text"].startswith(c["sections"][0])
        assert c["sections"][0].startswith("Test Item")


def test_split_table_repeats_its_header(chunks):
    table_chunks = [c for c in chunks if "Item 5 |" in c["text"] or "Item 100 |" in c["text"]]
    assert len({c["id"] for c in table_chunks}) == 2  # rows 5 and 100 ended up in different pieces
    assert all("Result | Ingredients | Crafting station" in c["text"] for c in table_chunks)


def test_history_is_kept_apart_and_tagged(chunks):
    history = [c for c in chunks if c["kind"] == "history"]
    assert len(history) == 1 and "Desktop 1.4.4" in history[0]["text"]
    assert all("History" not in s for c in chunks if c["kind"] == "content" for s in c["sections"])


def test_chunk_ids_follow_content_not_position():
    used = set()
    first = chunk_id("Zenith", "same text", used)
    assert first == chunk_id("Zenith", "same text", set())   # same text, same id
    assert chunk_id("Zenith", "same text", used) != first      # a duplicate on one page stays unique
    assert chunk_id("Zenith", "other text", set()) != first


@pytest.mark.parametrize("strategy", ["fixed", "semantic"])
def test_baseline_strategies(tmp_path, chunks, strategy):
    """The comparison baselines (§67): same limit and History split, title-only header."""
    page = tmp_path / "Test_Item.md"  # written by the chunks fixture
    records = chunk_page(page, LIMIT, 100, strategy)
    assert all(r["tokens"] <= LIMIT and r["strategy"] == strategy for r in records)
    assert all(r["text"].startswith("Test Item\n") for r in records)
    assert [r["kind"] for r in records if "Introduced" in r["text"]] == ["history"]
    assert any("Test Item > Notes" in r["sections"] for r in records)


def test_fixed_windows_overlap(tmp_path):
    page = tmp_path / "Long.md"
    page.write_text("# Long\n\n" + " ".join(f"word{i}" for i in range(2000)) + "\n", encoding="utf-8")
    records = chunk_page(page, LIMIT, 100, "fixed", size=200, overlap=40)
    assert len(records) > 5 and all(r["tokens"] <= 200 for r in records)
    first, second = records[0]["text"].split("\n", 1)[1], records[1]["text"].split("\n", 1)[1]
    assert first[-30:] in second[:300]  # the second window repeats the first's end (cut mid-word)


def test_fixed_windows_keep_the_size(tmp_path):
    page = tmp_path / "Accents.md"
    words = " ".join(f"Señor{i}—é…" for i in range(1500))  # slice edges may re-tokenize differently
    page.write_text(f"# Accents\n\n{words}\n", encoding="utf-8")
    assert all(r["tokens"] <= 200 for r in chunk_page(page, LIMIT, 100, "fixed", size=200, overlap=40))


def test_fixed_last_window_is_not_a_tiny_copy(tmp_path):
    """A page 3 tokens longer than one window: the second window used to hold
    those 3 tokens behind 40 copied ones; now it ends at the page end, full size."""
    from terraria_rag.chunk import tokenizer
    body = " ".join(f"word{i}" for i in range(100))  # under the 512 limit
    total = len(tokenizer().encode(body, add_special_tokens=False).ids)
    size = total - 3 + ntok("Tail\n")  # budget = total - 3
    page = tmp_path / "Tail.md"
    page.write_text(f"# Tail\n\n{body}\n", encoding="utf-8")
    records = chunk_page(page, LIMIT, 100, "fixed", size=size, overlap=40)
    assert len(records) == 2 and records[1]["tokens"] > size - 10


def test_fixed_long_title_shrinks_the_overlap(tmp_path):
    title = "A Very Long Page Title " * 6
    page = tmp_path / "Long_Title.md"
    page.write_text(f"# {title.strip()}\n\n" + " ".join(f"word{i}" for i in range(500)) + "\n", encoding="utf-8")
    records = chunk_page(page, LIMIT, 100, "fixed", size=80, overlap=50)  # raised ValueError before
    assert records and all(r["tokens"] <= 80 for r in records)


def test_semantic_units_keep_every_heading():
    from terraria_rag.chunk import semantic_units
    lines = [("Intro line.", "Pg"), ("## Crafting", "Pg > Crafting"),
             ("### Recipes", "Pg > Crafting > Recipes"), ("- Wood x3", "Pg > Crafting > Recipes")]
    text = "\n".join(u for u, _ in semantic_units("Pg", lines, LIMIT))
    assert "## Crafting" in text and "### Recipes" in text


def test_semantic_units_heading_that_does_not_fit_is_its_own_unit():
    from terraria_rag.chunk import semantic_units
    long_line = " ".join(f"w{i}" for i in range(160))  # fits alone, not with the heading under a small limit
    limit = ntok("Pg\n" + long_line)
    units = semantic_units("Pg", [("## Notes", "Pg > Notes"), (long_line, "Pg > Notes")], limit)
    assert units[0] == ("## Notes", "Pg > Notes") and units[1][0] == long_line
