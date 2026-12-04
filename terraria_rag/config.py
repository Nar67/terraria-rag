"""Settings shared by the pipeline scripts.

The embedding model is named here only: chunk.py sizes chunks with its
tokenizer and index.py/search.py embed with it, so they must agree. The index
records the model it was built with, and search.py refuses an index built
with a different one.
"""
import logging
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # the project root (the package is terraria_rag/)

# Everything generated lives in data/ (DEVLOG §108): the saved wiki pages, their
# text, the chunks, the index (vectors, BM25, facts, sprites), crafting trees.
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR") or HERE / "data")  # RAG_DATA_DIR: e.g. the e2e tests' demo data
HTML_DIR = DATA_DIR / "html"
TEXT_DIR = DATA_DIR / "text"
CHUNKS = DATA_DIR / "chunks.jsonl"
INDEX_DIR = DATA_DIR / "index"
TREES_DIR = DATA_DIR / "trees"
# The chunk indexes (vectors + BM25) can live elsewhere, to compare chunking
# strategies side by side (DEVLOG §67): RAG_SEARCH_INDEX=data/experiments/index-fixed
# (relative to the project root). The fact tables (index/facts.json) come
# from text/, not from chunks, so they stay.
SEARCH_INDEX_DIR = Path(os.environ.get("RAG_SEARCH_INDEX") or INDEX_DIR)
if not SEARCH_INDEX_DIR.is_absolute():
    SEARCH_INDEX_DIR = HERE / SEARCH_INDEX_DIR
CHROMA_DIR = SEARCH_INDEX_DIR / "chroma"
BM25_DIR = SEARCH_INDEX_DIR / "bm25"
BM25_META = BM25_DIR / "chunk_ids.json"
COLLECTION = "chunks"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_MAX_TOKENS = 512  # the model's limit, [CLS] and [SEP] included
# bge-*-en-v1.5 is trained with this prefix on queries only (not on passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Logging: every script logs status to stderr through loggers named "rag.*";
# results (search hits, answers, --show output) are printed to stdout, so they
# can be piped or saved without the status lines.
#   default  info and above from our scripts, warnings from libraries
#   -v       also our debug messages, and info from libraries
#   -q       only warnings and errors
NOISY_LIBRARIES = ("httpx", "httpcore", "urllib3", "huggingface_hub", "chromadb", "fastembed", "openai", "bm25s")


class _Formatter(logging.Formatter):
    def format(self, record):
        message = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname.lower()}: {message}"
        return message


def add_logging_args(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-v", "--verbose", action="store_true", help="show debug messages too")
    group.add_argument("-q", "--quiet", action="store_true", help="show only warnings and errors")


def setup_logging(args):
    verbose, quiet = getattr(args, "verbose", False), getattr(args, "quiet", False)
    handler = logging.StreamHandler()  # stderr
    handler.setFormatter(_Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO if verbose else logging.WARNING)
    logging.getLogger("rag").setLevel(logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO)
    if not verbose:
        for name in NOISY_LIBRARIES:
            logging.getLogger(name).setLevel(logging.ERROR)
        try:  # "Fetching 5 files" bars from model downloads
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
        except ImportError:
            pass


class Progress:
    """A "[ 37/133  28%  ~41 min left]" prefix for per-question output lines.

    The estimate is the average time per finished item so far times the
    items left; it settles after a few items."""

    def __init__(self, total):
        import time
        self.total, self.done, self.started, self._time = total, 0, time.time(), time.time

    def step(self):
        """Count one finished item and return the prefix for its line."""
        self.done += 1
        elapsed = self._time() - self.started
        left = elapsed / self.done * (self.total - self.done)
        eta = f"~{left / 60:.0f} min left" if left >= 60 else f"~{left:.0f} s left" if self.done < self.total else "done"
        width = len(str(self.total))
        return f"[{self.done:>{width}}/{self.total} {self.done / self.total:>4.0%}  {eta:>13}]"
