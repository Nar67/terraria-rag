"""Prometheus metrics (DEVLOG §111): counters built from the structured-log
events (obs.py), served as text at GET /metrics.

OVH AI Deploy scrapes /metrics from inside its network about twice a second
(§110); without this endpoint its monitoring had nothing and every scrape was
a 404. The numbers are the same as the JSON-lines streams', aggregated since
the process started: requests, answers, timings, tokens, cost, feedback and
refusals. No personal data: no questions, no IPs.
"""
import threading
from collections import defaultdict

_lock = threading.Lock()
_counters: defaultdict[tuple[str, frozenset], float] = defaultdict(float)  # (name, frozenset(labels)) -> value

HELP = {
    "rag_http_requests_total": ("counter", "API requests by route and status"),
    "rag_http_request_duration_seconds_sum": ("counter", "total time spent on API requests"),
    "rag_answers_total": ("counter", "answers by status (answered, partial, not_found) and model"),
    "rag_answer_duration_seconds_sum": ("counter", "total time to write answers"),
    "rag_answer_first_token_seconds_sum": ("counter", "total time to the first answer token"),
    "rag_answer_fallback_retries_total": ("counter", "answers retried without reasoning"),
    "rag_answers_cancelled_total": ("counter", "streamed answers stopped by the client"),
    "rag_llm_calls_total": ("counter", "model calls by kind (planner, answer, plain, retry)"),
    "rag_llm_tokens_total": ("counter", "model tokens by direction (input, output, reasoning)"),
    "rag_llm_cost_usd_total": ("counter", "model cost in USD from the server's price list"),
    "rag_feedback_total": ("counter", "answer feedback by rating"),
    "rag_refusals_total": ("counter", "refused or failed requests by reason (security stream)"),
    "rag_mcp_tool_calls_total": ("counter", "MCP tool calls by tool and result (hit, miss, refused)"),
}


def _add(name, value=1.0, **labels):
    if value:
        with _lock:
            _counters[(name, frozenset(labels.items()))] += value


def observe(stream, event, fields):
    """Called by obs.emit for every event, whether or not logs are written."""
    if stream == "metrics" and event == "http":
        _add("rag_http_requests_total", route=fields.get("route"), status=str(fields.get("status")))
        _add("rag_http_request_duration_seconds_sum", fields.get("duration_s") or 0, route=fields.get("route"))
    elif stream == "metrics" and event == "answer":
        _add("rag_answers_total", status=fields.get("status"), model=fields.get("gen_ai.request.model"))
        _add("rag_answer_duration_seconds_sum", fields.get("duration_s") or 0)
        _add("rag_answer_first_token_seconds_sum", fields.get("first_token_s") or 0)
        _add("rag_answer_fallback_retries_total", 1 if fields.get("retried_without_reasoning") else 0)
    elif stream == "metrics" and event == "answer_cancelled":
        _add("rag_answers_cancelled_total")
    elif stream == "metrics" and event == "mcp_tool":
        _add("rag_mcp_tool_calls_total", tool=fields.get("tool"), result=fields.get("result"))
    elif stream == "metrics" and event == "feedback":
        _add("rag_feedback_total", rating=fields.get("rating"))
    elif stream == "usage" and event == "llm_call":
        _add("rag_llm_calls_total", kind=fields.get("rag.call_kind"), model=fields.get("gen_ai.request.model"))
        _add("rag_llm_tokens_total", fields.get("gen_ai.usage.input_tokens") or 0, direction="input")
        _add("rag_llm_tokens_total", fields.get("gen_ai.usage.output_tokens") or 0, direction="output")
        _add("rag_llm_tokens_total", fields.get("rag.usage.reasoning_tokens") or 0, direction="reasoning")
        _add("rag_llm_cost_usd_total", fields.get("cost_usd") or 0)
    elif stream == "security":
        _add("rag_refusals_total", reason=event)


def _labels(labels):
    if not labels:
        return ""
    parts = [f'{k}="{str(v).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
             for k, v in sorted(labels) if v is not None]
    return "{" + ",".join(parts) + "}" if parts else ""


def render():
    """The Prometheus text exposition format (version 0.0.4)."""
    with _lock:
        items = sorted(_counters.items(), key=lambda kv: (kv[0][0], sorted(kv[0][1])))
    lines = []
    for name, (kind, text) in HELP.items():
        rows = [(labels, value) for (n, labels), value in items if n == name]
        lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]
        lines += [f"{name}{_labels(labels)} {value:g}" for labels, value in rows] or [f"{name} 0"]
    return "\n".join(lines) + "\n"


def reset():
    """For tests."""
    with _lock:
        _counters.clear()
