#!/usr/bin/env python3
"""Build the search indexes from chunks.jsonl (made by chunk.py).

Usage:
    uv run rag index
    RAG_SEARCH_INDEX=index-fixed uv run rag index --chunks chunks-fixed.jsonl

Writes two indexes under index/:
- index/chroma: every chunk embedded with bge-small-en-v1.5 (384 numbers per
  chunk, no query prefix on passages) in a ChromaDB collection, with its title,
  kind, sections and url as metadata. Cosine distance.
- index/bm25: a BM25 keyword index over the same chunk texts.

Embedding runs on the CPU and is the slow part, about 15 minutes for the whole
wiki the first time. It is incremental: a chunk whose text is unchanged since
the last run is not embedded again, chunks that no longer exist are deleted,
and an interrupted run keeps the batches it finished. The BM25 index is
rebuilt in full each time; that takes seconds.
"""
import argparse
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path

import bm25s
from fastembed import TextEmbedding

from .config import (
    BM25_DIR,
    BM25_META,
    CHUNKS,
    EMBED_MODEL,
    INDEX_DIR,
    SEARCH_INDEX_DIR,
    Progress,
    add_logging_args,
    setup_logging,
)
from .search import bm25_tokenize, open_collection

BATCH = 256  # chunks embedded and stored per step

log = logging.getLogger("rag.index")


def text_hash(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def metadata(r):
    # Chroma metadata values must be scalars, so the section list is joined.
    return {
        "title": r["title"],
        "kind": r["kind"],
        "sections": " | ".join(r["sections"]),
        "url": r["url"],
        "file": r["file"],
        "tokens": r["tokens"],
        "hash": text_hash(r["text"]),
    }


def check_target(chunks, index_dir, strategy, stored_strategy):
    """Why indexing these chunks into index_dir would be a mistake, or None.

    The main index/ holds the default chunks.jsonl and other chunk files go to
    their own index (RAG_SEARCH_INDEX), so a forgotten env var can't replace
    the main index; and an index never mixes chunking strategies (DEVLOG §67)."""
    default_chunks = chunks.resolve() == CHUNKS.resolve()
    main_index = index_dir.resolve() == INDEX_DIR.resolve()
    if main_index and not default_chunks:
        return (f"{chunks.name} would replace the main index; give it its own: "
                f"RAG_SEARCH_INDEX=index-NAME uv run rag index --chunks {chunks.name}")
    if default_chunks and not main_index:
        return f"{index_dir.name} is not the main index; index {CHUNKS.name} with RAG_SEARCH_INDEX unset"
    if stored_strategy and stored_strategy != strategy:
        return f"{index_dir.name} holds {stored_strategy} chunks, {chunks.name} has {strategy} chunks"
    return None


def chunk_strategy(records):
    """The chunking strategy of a chunks file (files from before §67 are "structure")."""
    found = {r.get("strategy", "structure") for r in records}
    if len(found) != 1:
        sys.exit(f"the chunks file mixes strategies: {', '.join(sorted(found))}")
    return found.pop()


def build_vectors(records, build, strategy):
    collection = open_collection(create=True)
    # A fresh build stamp only once every vector below is stored.
    collection.modify(metadata={"model": EMBED_MODEL, "build": "incomplete", "strategy": strategy})
    stored = collection.get(include=["metadatas"])
    stored_hash = {cid: m.get("hash") for cid, m in zip(stored["ids"], stored["metadatas"], strict=True)}

    wanted = {r["id"] for r in records}
    stale = [cid for cid in stored_hash if cid not in wanted]
    for i in range(0, len(stale), 5000):
        collection.delete(ids=stale[i:i + 5000])

    todo = [r for r in records if stored_hash.get(r["id"]) != text_hash(r["text"])]
    log.info(f"vectors: {len(records) - len(todo)} chunks up to date, {len(todo)} to embed, "
             f"{len(stale)} removed")
    if todo:
        embed(collection, todo)
    collection.modify(metadata={"model": EMBED_MODEL, "build": build, "strategy": strategy})


def embed(collection, todo):
    # Similar lengths in a batch mean less padding, so sort by length.
    todo.sort(key=lambda r: r["tokens"])
    model = TextEmbedding(EMBED_MODEL)
    # Progress per batch in eval.py's format, for the Eval runs view in Paseo.
    progress = Progress((len(todo) + BATCH - 1) // BATCH)
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        vectors = [v.tolist() for v in model.embed([r["text"] for r in batch], batch_size=32)]
        collection.upsert(
            ids=[r["id"] for r in batch],
            embeddings=vectors,
            documents=[r["text"] for r in batch],
            metadatas=[metadata(r) for r in batch],
        )
        log.info(f"{progress.step()} ok batch-{i // BATCH + 1}  ({i + len(batch)}/{len(todo)} chunks embedded)")


def build_bm25(records, build, strategy):
    retriever = bm25s.BM25()
    retriever.index(bm25_tokenize([r["text"] for r in records]), show_progress=False)
    # Save to a temporary folder and swap it in, so an interruption never
    # leaves a half-written index behind.
    tmp = BM25_DIR.with_name(BM25_DIR.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    retriever.save(str(tmp))
    (tmp / BM25_META.name).write_text(json.dumps({
        "build": build,
        "strategy": strategy,
        "ids": [r["id"] for r in records],
        "kinds": [r["kind"] for r in records],
    }))
    if BM25_DIR.exists():
        shutil.rmtree(BM25_DIR)
    tmp.rename(BM25_DIR)
    log.info(f"bm25: indexed {len(records)} chunks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=Path, default=CHUNKS, help="chunks file (default chunks.jsonl)")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)
    if not args.chunks.exists():
        sys.exit(f"{args.chunks} not found; run: uv run rag chunk")
    data = args.chunks.read_bytes()
    records = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    strategy = chunk_strategy(records)
    stored = json.loads(BM25_META.read_text()).get("strategy") if BM25_META.exists() else None
    if stored is None and BM25_META.exists():
        stored = "structure"  # indexes from before §67
    problem = check_target(args.chunks, SEARCH_INDEX_DIR, strategy, stored)
    if problem:
        sys.exit(problem)
    log.info(f"indexing {args.chunks.name} ({strategy} chunks) into {SEARCH_INDEX_DIR}")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        sys.exit(f"{args.chunks} has duplicate ids")
    # Both indexes get this stamp; search.py warns when they differ.
    build = hashlib.sha1(EMBED_MODEL.encode() + b"\0" + data).hexdigest()[:16]
    build_vectors(records, build, strategy)  # slow and resumable, so first
    build_bm25(records, build, strategy)
    log.info(f"done (build {build})")


if __name__ == "__main__":
    main()
