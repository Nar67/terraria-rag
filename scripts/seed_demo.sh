#!/bin/sh
# Build a small demo index from the 8 sample wiki pages in samples/, for anyone
# without the full wiki download (4,000+ pages at 1 request/second). Runs in
# the container (compose profile "demo"); writes index/ (chunks, vectors, BM25,
# facts). Re-running rebuilds it.
set -e
cd /app
mkdir -p html
for f in samples/*.html; do
    gzip -c "$f" > "html/$(basename "$f").gz"
done
python download.py --from-html     # html/ -> text/ (no network)
python chunk.py                    # text/ -> chunks.jsonl
python index.py                    # chunks.jsonl -> index/chroma + index/bm25
python facts.py                    # html/ -> index/facts.json
echo "demo index ready: $(ls html | wc -l) pages"
