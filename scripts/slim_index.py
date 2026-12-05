"""Copy the search index for shipping in an image, without Chroma's full-text
search tables (DEVLOG §115).

    uv run python scripts/slim_index.py data/index /path/to/build/index

Chroma keeps an FTS5 trigram index of every chunk (~137 MB of the 285 MB
SQLite file). The app never searches it: keyword search is the separate BM25
index, and Chroma is only queried by vector and by metadata. The table is
emptied, not dropped, so Chroma's schema stays as it expects; then VACUUM
gives the space back. The source index is never modified.
"""
import shutil
import sqlite3
import sys
from pathlib import Path


def size_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if not (src / "chroma" / "chroma.sqlite3").is_file():
        sys.exit(f"{src} has no chroma/chroma.sqlite3")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    db = sqlite3.connect(dst / "chroma" / "chroma.sqlite3")
    rows = db.execute("SELECT COUNT(*) FROM embedding_fulltext_search").fetchone()[0]
    db.execute("DELETE FROM embedding_fulltext_search")
    # FTS5 only marks rows deleted; merging its segments drops them for real
    db.execute("INSERT INTO embedding_fulltext_search(embedding_fulltext_search) VALUES('optimize')")
    db.commit()
    db.execute("VACUUM")
    db.close()
    print(f"{src} ({size_mb(src):.0f} MB) -> {dst} ({size_mb(dst):.0f} MB); "
          f"emptied the full-text table ({rows} rows)")


if __name__ == "__main__":
    main()
