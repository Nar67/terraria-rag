import importlib.util
import sqlite3
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "slim_index.py"
spec = importlib.util.spec_from_file_location("slim_index", SCRIPT)
slim_index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slim_index)


def make_index(root):
    (root / "chroma").mkdir(parents=True)
    (root / "bm25").mkdir()
    (root / "bm25" / "chunk_ids.json").write_text("[]")
    db = sqlite3.connect(root / "chroma" / "chroma.sqlite3")
    db.execute("CREATE VIRTUAL TABLE embedding_fulltext_search USING fts5(string_value, tokenize='trigram')")
    db.execute("CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT)")
    for i in range(300):
        text = f"King Slime drops Royal Gel and Slime Staff, chunk {i} " * 20
        db.execute("INSERT INTO embedding_fulltext_search(string_value) VALUES (?)", (text,))
        db.execute("INSERT INTO embedding_metadata VALUES (?, 'chroma:document', ?)", (i, text))
    db.commit()
    db.close()


def test_slim_copy_empties_full_text_search_keeps_the_rest_and_leaves_the_source(tmp_path, monkeypatch):
    src, dst = tmp_path / "index", tmp_path / "out"
    make_index(src)
    before = (src / "chroma" / "chroma.sqlite3").stat().st_size
    monkeypatch.setattr(sys, "argv", ["slim_index.py", str(src), str(dst)])
    slim_index.main()
    db = sqlite3.connect(dst / "chroma" / "chroma.sqlite3")
    assert db.execute("SELECT COUNT(*) FROM embedding_fulltext_search").fetchone()[0] == 0  # table kept, empty
    assert db.execute("SELECT COUNT(*) FROM embedding_metadata").fetchone()[0] == 300
    assert (dst / "chroma" / "chroma.sqlite3").stat().st_size < before / 2
    assert (dst / "bm25" / "chunk_ids.json").read_text() == "[]"
    src_db = sqlite3.connect(src / "chroma" / "chroma.sqlite3")
    assert src_db.execute("SELECT COUNT(*) FROM embedding_fulltext_search").fetchone()[0] == 300  # untouched
