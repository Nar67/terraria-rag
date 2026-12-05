"""Observability: structured JSON-lines logs, one stream per reader (DEVLOG F.28, §107).

Streams (each a logger and, with RAG_LOG_DIR set, a file rotated at UTC
midnight and kept RETENTION[stream] days):
- app       warnings, errors and startup (rag.* loggers; also stderr as text)
- metrics   one "http" event per API request, one "answer" event per answer
            (with its retrieval steps), "feedback" and "answer_cancelled"
- usage     one "llm_call" event per model call: tokens and cost
- security  refusals and anomalies (429, 503 cap/queue, errors); client IPs
            only as a salted hash whose salt changes every UTC day
- questions the question and the agent's search queries (personal data):
            only with RAG_LOG_QUESTIONS=1, kept 14 days

Every line: {"v": schema version, "ts", "stream", "event", "request_id", ...}.
Field names for model calls follow the OpenTelemetry GenAI semantic
conventions (gen_ai.*; still "development" status), so the files can be
loaded into an OTel backend later. No API keys or raw IPs are ever written.
"""
import contextvars
import datetime as dt
import hashlib
import hmac
import json
import logging
import logging.handlers
import os
import secrets
import threading
import uuid
from pathlib import Path
from typing import Any

from . import metrics

SCHEMA = 1
STREAMS = ("app", "metrics", "usage", "security", "questions")
RETENTION = {"app": 30, "metrics": 90, "usage": 365, "security": 30, "questions": 14}  # days

request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
call_kind: contextvars.ContextVar[str | None] = contextvars.ContextVar("call_kind", default=None)  # set by callers: "retry", ...

_loggers: dict[str, logging.Logger] = {}
_salt: dict[str, Any] = {"day": None, "key": b""}
_salt_lock = threading.Lock()


def new_request_id():
    rid = uuid.uuid4().hex[:16]
    request_id.set(rid)
    return rid


class JsonFormatter(logging.Formatter):
    """A record's `fields` dict as one JSON line; plain log records (the app
    stream) become {"event": "log", "level", "logger", "message"}."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def format(self, record):
        fields = getattr(record, "fields", None)
        line = {"v": SCHEMA,
                "ts": dt.datetime.fromtimestamp(record.created, dt.UTC).isoformat(timespec="milliseconds"),
                "stream": self.stream, "request_id": getattr(record, "request_id", None) or request_id.get()}
        if fields is None:
            line.update(event="log", level=record.levelname, logger=record.name, message=record.getMessage())
            if record.exc_info:
                line["exception"] = self.formatException(record.exc_info)
        else:
            line.update(fields)
        return json.dumps(line, ensure_ascii=False, default=str)


def _file_handler(directory, stream):
    handler = logging.handlers.TimedRotatingFileHandler(
        Path(directory) / f"{stream}.jsonl", when="midnight", utc=True,
        backupCount=RETENTION[stream], encoding="utf-8")
    handler.setFormatter(JsonFormatter(stream))
    return handler


def setup(directory=None, questions=None):
    """Set up the streams. directory: RAG_LOG_DIR (None = no files: the
    streams are silent, the app stream still goes to stderr through the
    usual logging setup). questions: RAG_LOG_QUESTIONS (default off)."""
    directory = directory if directory is not None else os.environ.get("RAG_LOG_DIR") or None
    if questions is None:
        questions = os.environ.get("RAG_LOG_QUESTIONS", "") not in ("", "0")
    for stream in STREAMS:
        logger = logging.getLogger(f"obs.{stream}")
        logger.handlers[:] = []
        logger.propagate = False
        logger.setLevel(logging.INFO)
        if directory and (stream != "questions" or questions):
            Path(directory).mkdir(parents=True, exist_ok=True)
            if stream == "app":  # the rag.* loggers' warnings and errors, as JSON
                handler = _file_handler(directory, stream)
                handler.setLevel(logging.WARNING)
                rag = logging.getLogger("rag")
                rag.handlers[:] = [h for h in rag.handlers if not getattr(h, "_obs", False)]
                handler._obs = True
                rag.addHandler(handler)
                logger.addHandler(_file_handler(directory, stream))
            else:
                logger.addHandler(_file_handler(directory, stream))
        else:
            logger.addHandler(logging.NullHandler())
        _loggers[stream] = logger
    return directory


def emit(stream, event, **fields):
    """Write one event to a stream (a no-op until setup() ran with a directory),
    and count it for GET /metrics (metrics.py) in any case."""
    metrics.observe(stream, event, fields)
    logger = _loggers.get(stream)
    if logger is None or not logger.handlers or isinstance(logger.handlers[0], logging.NullHandler):
        return
    logger.info(event, extra={"fields": {"event": event, **fields}})


def enabled(stream):
    logger = _loggers.get(stream)
    return bool(logger and logger.handlers and not isinstance(logger.handlers[0], logging.NullHandler))


def ip_hash(ip, now=None):
    """A client IP as a 12-hex HMAC with a random salt that changes every UTC
    day and is never stored: the same client is recognisable within a day
    (abuse patterns), not across days, and the raw IP is never written."""
    day = (now or dt.datetime.now(dt.UTC)).date()
    with _salt_lock:
        if _salt["day"] != day:
            _salt["day"], _salt["key"] = day, secrets.token_bytes(32)
        key = _salt["key"]
    return hmac.new(key, (ip or "?").encode(), hashlib.sha256).hexdigest()[:12]


# Prices per token by model, from the server's /v1/models (OVH publishes
# "pricing": {"prompt", "completion"} in USD per token). None = unknown.
_prices: dict[str, Any] = {}
_prices_lock = threading.Lock()


def prices(fetch):
    """{model: (input_per_token, output_per_token)}, fetched once with
    fetch() -> list of model dicts; {} if the server has no prices."""
    with _prices_lock:
        if "_loaded" not in _prices:
            _prices["_loaded"] = True
            try:
                for m in fetch() or []:
                    p = m.get("pricing") or {}
                    if "prompt" in p and "completion" in p:
                        _prices[m["id"]] = (float(p["prompt"]), float(p["completion"]))
            except Exception as e:  # noqa: BLE001 - no prices: costs stay null
                logging.getLogger("rag.obs").warning(f"no model prices: {type(e).__name__}")
        return {k: v for k, v in _prices.items() if k != "_loaded"}


def cost(model, input_tokens, output_tokens, price_list):
    p = price_list.get(model)
    if p is None or input_tokens is None or output_tokens is None:
        return None
    return round(input_tokens * p[0] + output_tokens * p[1], 8)
