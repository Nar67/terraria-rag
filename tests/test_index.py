"""index.py's guard against indexing chunks into the wrong index (DEVLOG §68)."""
import pytest

from terraria_rag.config import CHUNKS, HERE, INDEX_DIR
from terraria_rag.index import check_target, chunk_strategy


def test_default_chunks_into_the_main_index():
    assert check_target(CHUNKS, INDEX_DIR, "structure", "structure") is None
    assert check_target(CHUNKS, INDEX_DIR, "structure", None) is None  # first build


def test_other_chunks_never_replace_the_main_index():
    assert "would replace the main index" in check_target(HERE / "chunks-fixed.jsonl", INDEX_DIR, "fixed", "structure")


def test_default_chunks_only_into_the_main_index():
    assert "not the main index" in check_target(CHUNKS, HERE / "index-fixed", "structure", None)


def test_an_index_keeps_one_strategy():
    assert check_target(HERE / "chunks-fixed.jsonl", HERE / "index-fixed", "fixed", None) is None
    assert "holds semantic chunks" in check_target(HERE / "chunks-fixed.jsonl", HERE / "index-fixed", "fixed", "semantic")


def test_chunk_strategy():
    assert chunk_strategy([{"id": "a"}]) == "structure"  # chunk files from before §67
    assert chunk_strategy([{"strategy": "fixed"}, {"strategy": "fixed"}]) == "fixed"
    with pytest.raises(SystemExit):
        chunk_strategy([{"strategy": "fixed"}, {"strategy": "semantic"}])
