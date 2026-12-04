#!/bin/sh
# Build a small demo index from the 8 sample wiki pages in samples/, for anyone
# without the full wiki download (4,000+ pages at 1 request/second). Runs in
# the container (compose profile "demo"); writes data/ (text, chunks, and the
# index: vectors, BM25, facts). Re-running rebuilds it.
set -e
cd /app
mkdir -p data/html
for f in samples/*.html; do
    gzip -c "$f" > "data/html/$(basename "$f").gz"
done
python -m terraria_rag.download --from-html   # data/html -> data/text (no network)
python -m terraria_rag.chunk                  # data/text -> data/chunks.jsonl
python -m terraria_rag.index                  # chunks -> data/index/chroma + bm25
python -m terraria_rag.facts                  # data/html -> data/index/facts.json
echo "demo index ready: $(ls data/html | wc -l) pages"
