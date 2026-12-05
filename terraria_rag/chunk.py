#!/usr/bin/env python3
"""Split the wiki pages in text/ into chunks for retrieval.

Usage:
    uv run rag chunk                          # text/*.md -> chunks.jsonl
    uv run rag chunk text/Zenith.md --show    # print one page's chunks instead
    uv run rag chunk --strategy fixed -o chunks-fixed.jsonl   # see Strategies

Every chunk fits the embedding model: counted with the bge-small-en-v1.5
tokenizer, [CLS] and [SEP] included, it is at most --max-tokens (512) long,
so the model never truncates it.

How a page is split:
- Each chunk starts with its context path, e.g. "Zenith > Crafting > Recipes",
  so a section still says what it is about on its own.
- A page, or a section, that fits whole stays one chunk. One that does not is
  split at its subheadings, then at blank lines, then at line breaks, then at
  sentence ends, and as a last resort at token boundaries.
- A table or infobox split into pieces repeats its first line (the column
  header, or "Infobox: <name>") in every piece.
- Neighbouring chunks of the same page are merged while one of them is under
  --min-tokens and the result still fits.
- "History" sections (the per-version changelog) are chunked on their own,
  never merged with other text, and tagged "kind": "history"; every other
  chunk is "kind": "content". Their "Now does X" / "Previously Y" lines read
  as current facts out of context, so search should leave them out unless
  the question is about versions or changes.

Strategies (--strategy; compared in DEVLOG §67). The above is "structure",
the default. Two baselines for comparison, both under the same 512-token
limit and the same History split, both starting each chunk with the page
title only (no section path, so the headings' help shows in the comparison):
- fixed: windows of --size tokens over the page text, the next window
  starting --overlap tokens before the previous one ended. Cuts anywhere,
  tables included.
- semantic: the page as sentences (a line, or a sentence of a long line;
  a heading joins the unit after it), each embedded with bge-small; a chunk
  ends where the distance between neighbouring units (each averaged with its
  two neighbours, to smooth out single short lines) is in the page's top
  (100 - --breakpoint) %, or where the next unit would not fit. Small chunks
  are merged like above.
A chunk's "sections" lists the sections its text comes from either way, so
eval.py's section targets still work.
"""
import argparse
import hashlib
import json
import logging
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .config import CHUNKS, EMBED_MAX_TOKENS, EMBED_MODEL, HERE, TEXT_DIR, Progress, add_logging_args, setup_logging

log = logging.getLogger("rag.chunk")

HEADING = re.compile(r"^(#{2,6})\s+(.*\S)\s*$")
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
BLANK_LINES = re.compile(r"\n\s*\n")

_tok = None


def tokenizer():
    """The embedding model's tokenizer, loaded on first use.

    Fetched through huggingface_hub (cached after the first run) rather than
    Tokenizer.from_pretrained, whose own downloader prints a warning that
    logging cannot silence."""
    global _tok
    if _tok is None:
        _tok = Tokenizer.from_file(hf_hub_download(EMBED_MODEL, "tokenizer.json"))
        _tok.no_truncation()
        _tok.no_padding()
    return _tok


def ntok(text):
    """Token count as the model sees it, including [CLS] and [SEP]."""
    return len(tokenizer().encode(text).ids)


@dataclass
class Node:
    path: list  # ["Zenith", "Crafting", "Recipes"]
    body: list = field(default_factory=list)  # lines before the first child
    children: list = field(default_factory=list)


@dataclass
class Chunk:
    sections: list  # context paths of the parts, e.g. ["Zenith > Notes"]
    text: str


def parse(md, fallback_title):
    """Turn a page into a tree of headings. Returns (root node, source url)."""
    lines = md.splitlines()
    title, url = fallback_title, ""
    if lines and lines[0].startswith("# "):
        title = lines.pop(0)[2:].strip()
    # The Source and License lines sit right under the title; keep them out of the text.
    while lines and (not lines[0].strip() or lines[0].startswith(("Source: ", "License: "))):
        line = lines.pop(0)
        if line.startswith("Source: "):
            url = line[len("Source: "):].strip()

    root = Node([title])
    stack = [(1, root)]
    for line in lines:
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            while stack[-1][0] >= level:
                stack.pop()
            node = Node(stack[-1][1].path + [m.group(2)])
            stack[-1][1].children.append(node)
            stack.append((level, node))
        else:
            stack[-1][1].body.append(line)
    return root, url


def body_text(node):
    return BLANK_LINES.sub("\n\n", "\n".join(node.body)).strip()


def render(node):
    """The node's whole text, its subsections included under their headings."""
    parts = [body_text(node)]
    for child in node.children:
        inner = render(child)
        if inner:
            parts.append("#" * len(child.path) + " " + child.path[-1] + "\n" + inner)
    return "\n\n".join(p for p in parts if p)


def compose(header, body):
    return header + "\n" + body


def fits(header, body, limit):
    return ntok(compose(header, body)) <= limit


def pack(header, units, sep, limit):
    """Greedily join units (each of which fits) into as few pieces as fit."""
    pieces: list[Any] = []
    current: list[Any] = []
    for unit in units:
        if current and not fits(header, sep.join(current + [unit]), limit):
            pieces.append(sep.join(current))
            current = []
        current.append(unit)
    if current:
        pieces.append(sep.join(current))
    return pieces


def hard_split(header, text, limit):
    """Cut text at token boundaries into pieces that fit. The last resort."""
    budget = limit - ntok(compose(header, ""))
    if budget < 16:
        raise ValueError(f"context path too long to leave room for text: {header!r}")
    offsets = tokenizer().encode(text, add_special_tokens=False).offsets
    pieces, i = [], 0
    while i < len(offsets):
        j = min(i + budget, len(offsets))
        while True:
            piece = text[offsets[i][0]:offsets[j - 1][1]].strip()
            # Re-tokenizing a slice can differ slightly at its edges, so check again.
            if fits(header, piece, limit) or j - i == 1:
                break
            j -= max(1, (j - i) // 20)
        if piece:
            pieces.append(piece)
        i = j
    return pieces


def split_line(header, line, limit):
    """Split one over-long line into pieces that fit: sentences first, then tokens."""
    if fits(header, line, limit):
        return [line]
    sentences = SENTENCE_END.split(line)
    if len(sentences) == 1:
        return hard_split(header, line, limit)
    units = []
    for sentence in sentences:
        units += split_line(header, sentence, limit)
    return pack(header, units, " ", limit)


def is_table(lines):
    return len(lines) > 1 and " | " in lines[0] and sum(" | " in l for l in lines) > 1


def split_block(header, block, limit):
    """Split one paragraph, list, table or infobox into pieces that fit."""
    if fits(header, block, limit):
        return [block]
    lines = block.split("\n")
    if len(lines) == 1:
        return split_line(header, block, limit)
    repeat = lines[0] if is_table(lines) or lines[0].startswith("Infobox:") else None
    if repeat and not fits(compose(header, repeat), "x" * 50, limit):
        repeat = None  # a header row that long leaves no room; split it like any text
    if repeat:
        row_header = compose(header, repeat)
        units = [u for line in lines[1:] for u in split_line(row_header, line, limit)]
        return [compose(repeat, p) for p in pack(row_header, units, "\n", limit)]
    units = [u for line in lines for u in split_line(header, line, limit)]
    return pack(header, units, "\n", limit)


def split_body(header, text, limit):
    units = [u for block in BLANK_LINES.split(text) for u in split_block(header, block, limit)]
    return pack(header, units, "\n\n", limit)


def chunk_node(node, limit):
    """Chunks for a node: whole if it fits, else its own text and each child apart."""
    header = " > ".join(node.path)
    whole = render(node)
    if not whole:
        return []
    if fits(header, whole, limit):
        return [Chunk([header], compose(header, whole))]
    chunks = []
    own = body_text(node)
    if own:
        chunks += [Chunk([header], compose(header, p)) for p in split_body(header, own, limit)]
    for child in node.children:
        chunks += chunk_node(child, limit)
    return chunks


def merge_small(chunks, limit, minimum):
    """Merge neighbours while one of them is small and the result still fits."""
    merged: list[Any] = []
    for chunk in chunks:
        if merged:
            prev = merged[-1]
            small = ntok(prev.text) < minimum or ntok(chunk.text) < minimum
            text = prev.text + "\n\n" + chunk.text
            if small and ntok(text) <= limit:
                merged[-1] = Chunk(prev.sections + chunk.sections, text)
                continue
        merged.append(chunk)
    return merged


def pull_sections(node, name):
    """Remove the subsections called `name` from the tree and return them."""
    pulled = [c for c in node.children if c.path[-1] == name]
    node.children = [c for c in node.children if c.path[-1] != name]
    for child in node.children:
        pulled += pull_sections(child, name)
    return pulled


def chunk_id(title, text, used):
    """'Zenith#3f2a9c1b0d4e': page title plus a hash of the chunk's text.

    Ids follow the content, not the position, so an edit near the top of a
    page changes the ids of the edited chunks only and index.py re-embeds
    just those. `used` makes identical chunks on one page still unique."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    n = 12
    while f"{title}#{digest[:n]}" in used:
        n += 1
    cid = f"{title}#{digest[:n]}"
    used.add(cid)
    return cid


def flatten(node):
    """The node's text as (line, section path) pairs, headings included."""
    header = " > ".join(node.path)
    lines = [(line, header) for line in body_text(node).split("\n") if line.strip()]
    for child in node.children:
        sub = flatten(child)
        if sub:
            lines += [("#" * len(child.path) + " " + child.path[-1], " > ".join(child.path))] + sub
    return lines


def fixed_chunks(title, lines, limit, size, overlap):
    """Windows of `size` tokens (title line, [CLS] and [SEP] included), each
    starting `overlap` tokens before the previous one ended."""
    text, spans = "", []
    for line, header in lines:
        text += "\n" if text else ""
        spans.append((len(text), header))
        text += line
    if not text:
        return []
    offsets = tokenizer().encode(text, add_special_tokens=False).offsets
    cap = min(size, limit)
    budget = cap - ntok(compose(title, ""))
    if budget <= overlap:  # a long title: shrink the overlap for this page rather than fail the run
        log.warning(f"{title}: the title leaves {budget} tokens per window; overlap cut to {max(0, budget // 2)}")
        budget, overlap = max(budget, 1), max(0, budget // 2)
    chunks, i = [], 0
    while i < len(offsets):
        j = min(i + budget, len(offsets))
        while True:
            start, end = offsets[i][0], offsets[j - 1][1]
            piece = text[start:end].strip()
            # Re-tokenizing a slice can differ slightly at its edges, so check again.
            if fits(title, piece, cap) or j - i == 1:
                break
            j -= 1
        sections = [h for k, (pos, h) in enumerate(spans)
                    if pos < end and (k + 1 == len(spans) or spans[k + 1][0] > start)]
        if piece:
            chunks.append(Chunk(list(dict.fromkeys(sections)), compose(title, piece)))
        if j == len(offsets):
            break
        # The last window ends at the page's end and is full size, not a few
        # new tokens behind a copy of the previous window's overlap.
        i = max(min(j - overlap, len(offsets) - budget), i + 1)
    return chunks


_embedder = None


def embed_units(texts):
    """Unit vectors for the semantic strategy (bge-small, as for passages)."""
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(EMBED_MODEL)
    import numpy as np
    vectors = np.array(list(_embedder.embed(texts, batch_size=64)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def semantic_units(title, lines, limit):
    """Sentence-sized units, each with its section path; headings join the next
    unit. Consecutive headings ("## Crafting" right before "### Recipes") are
    all kept, and headings that don't fit with the next unit become a unit of
    their own: their words matter for search."""
    units, pending, pending_header = [], [], None
    for line, header in lines:
        if HEADING.match(line):
            pending_header = pending_header or header
            pending.append(line)
            continue
        parts = [p for s in SENTENCE_END.split(line) for p in split_line(title, s, limit)] \
            if not fits(title, line, limit) or len(line) > 300 else [line]
        parts = [p for p in parts if p.strip()]
        if pending:
            headings = "\n".join(pending)
            joined = headings + "\n" + parts[0] if parts else headings
            if parts and fits(title, joined, limit):
                parts[0] = joined
            else:
                units.append((headings, pending_header))
            pending, pending_header = [], None
        units += [(p, header) for p in parts]
    if pending:
        units.append(("\n".join(pending), pending_header))
    return units


def semantic_chunks(title, lines, limit, breakpoint):
    import numpy as np
    units = semantic_units(title, lines, limit)
    if not units:
        return []
    breaks = set()
    if len(units) > 2:
        v = embed_units([u for u, _ in units])
        # Each unit averaged with its neighbours: one short line ("- Wood") on
        # its own says little about the topic.
        smooth = np.array([v[max(0, i - 1):i + 2].mean(axis=0) for i in range(len(v))])
        smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
        distance = 1 - (smooth[:-1] * smooth[1:]).sum(axis=1)
        cut = np.percentile(distance, breakpoint)
        breaks = {i + 1 for i, d in enumerate(distance) if d > cut}
    chunks: list[Any] = []
    current: list[Any] = []
    sections: list[Any] = []
    for i, (unit, header) in enumerate(units):
        if current and (i in breaks or not fits(title, "\n".join(current + [unit]), limit)):
            chunks.append(Chunk(list(dict.fromkeys(sections)), compose(title, "\n".join(current))))
            current, sections = [], []
        current.append(unit)
        sections.append(header)
    chunks.append(Chunk(list(dict.fromkeys(sections)), compose(title, "\n".join(current))))
    return chunks


def merge_small_flat(chunks, title, limit, minimum):
    """merge_small for chunks that start with the title only: join their bodies,
    so the title isn't repeated inside a merged chunk."""
    def body(c):
        return c.text[len(title) + 1:]
    merged: list[Any] = []
    for chunk in chunks:
        if merged:
            prev = merged[-1]
            small = ntok(prev.text) < minimum or ntok(chunk.text) < minimum
            text = compose(title, body(prev) + "\n" + body(chunk))
            if small and ntok(text) <= limit:
                merged[-1] = Chunk(list(dict.fromkeys(prev.sections + chunk.sections)), text)
                continue
        merged.append(chunk)
    return merged


STRATEGIES = ("structure", "fixed", "semantic")


def split_tree(node, strategy, limit, minimum, size=300, overlap=50, breakpoint=90):
    """Chunks for a page (or a History section) by the chosen strategy."""
    if strategy == "structure":
        return merge_small(chunk_node(node, limit), limit, minimum)
    title = node.path[0]
    lines = flatten(node)
    if strategy == "fixed":
        return fixed_chunks(title, lines, limit, size, overlap)
    if strategy == "semantic":
        return merge_small_flat(semantic_chunks(title, lines, limit, breakpoint), title, limit, minimum)
    raise ValueError(f"unknown strategy {strategy!r}")


def chunk_page(path, limit, minimum, strategy="structure", **options):
    root, url = parse(path.read_text(encoding="utf-8"), path.stem)
    history = pull_sections(root, "History")
    content_chunks = split_tree(root, strategy, limit, minimum, **options)
    if strategy == "structure":  # small History pieces merge across History sections too
        history_chunks = merge_small([c for h in history for c in chunk_node(h, limit)], limit, minimum)
    else:
        history_chunks = [c for h in history for c in split_tree(h, strategy, limit, minimum, **options)]
    tagged = [("content", c) for c in content_chunks] + [("history", c) for c in history_chunks]
    title = root.path[0]
    records: list[Any] = []
    used: set[str] = set()
    for i, (kind, chunk) in enumerate(tagged):
        tokens = ntok(chunk.text)
        if tokens > limit:  # cannot happen if the splitting above is right
            raise AssertionError(f"{path.name} chunk {i} has {tokens} tokens")
        records.append({
            "id": chunk_id(title, chunk.text, used),
            "title": title,
            "position": i,
            "kind": kind,
            "strategy": strategy,
            "sections": chunk.sections,
            "url": url,
            "file": str(path.relative_to(HERE)) if path.is_relative_to(HERE) else str(path),
            "tokens": tokens,
            "text": chunk.text,
        })
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="pages to chunk (default: text/*.md)")
    ap.add_argument("-o", "--output", type=Path, default=CHUNKS)
    ap.add_argument("--max-tokens", type=int, default=EMBED_MAX_TOKENS,
                    help=f"hard limit per chunk (default and maximum {EMBED_MAX_TOKENS}, the model's limit)")
    ap.add_argument("--min-tokens", type=int, default=100, help="merge chunks smaller than this (default 100)")
    ap.add_argument("--strategy", choices=STRATEGIES, default="structure",
                    help="how to split pages (default structure; the others are baselines, see above)")
    ap.add_argument("--size", type=int, default=300, help="fixed: tokens per window (default 300)")
    ap.add_argument("--overlap", type=int, default=50, help="fixed: tokens shared by neighbours (default 50)")
    ap.add_argument("--breakpoint", type=float, default=90,
                    help="semantic: split where the distance is above this percentile of the page's (default 90)")
    ap.add_argument("--show", action="store_true", help="print the chunks instead of writing them")
    add_logging_args(ap)
    args = ap.parse_args()
    setup_logging(args)

    if args.max_tokens > EMBED_MAX_TOKENS:
        sys.exit(f"--max-tokens above {EMBED_MAX_TOKENS} would let {EMBED_MODEL} truncate chunks")
    files = args.files or sorted(TEXT_DIR.glob("*.md"))
    if not files:
        sys.exit("no pages found; run download.py first")

    records = []
    # Progress lines in eval.py's format ("[ 37/133  28%  ~41 min left] ok Page"),
    # so the Eval runs view in Paseo can follow a long (semantic) run.
    progress, every = Progress(len(files)), 20 if args.strategy == "semantic" else 500
    for n, path in enumerate(files, 1):
        records += chunk_page(path.resolve(), args.max_tokens, args.min_tokens, args.strategy,
                              size=args.size, overlap=args.overlap, breakpoint=args.breakpoint)
        prefix = progress.step()
        if not args.show and (n % every == 0 or n == len(files)):
            log.info(f"{prefix} ok {path.stem}  ({len(records)} chunks)")

    if args.show:
        for r in records:
            print(f"===== {r['id']} [{r['kind']}]  ({r['tokens']} tokens)  {' | '.join(r['sections'])}")
            print(r["text"])
            print()
    else:
        with args.output.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log.info(f"wrote {len(records)} chunks from {len(files)} pages to {args.output.name}")

    sizes = sorted(r["tokens"] for r in records)
    log.info(
        f"tokens per chunk: min {sizes[0]}, median {statistics.median(sizes):.0f}, "
        f"p90 {sizes[int(len(sizes) * 0.9)]}, max {sizes[-1]} (limit {args.max_tokens})"
    )


if __name__ == "__main__":
    main()
