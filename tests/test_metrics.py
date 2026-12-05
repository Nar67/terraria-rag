"""GET /metrics (metrics.py, DEVLOG §111): Prometheus counters from the log events."""
import logging

import pytest
from test_api import answer_with, client  # noqa: F401  (pytest fixture)

from terraria_rag import api, metrics, obs


@pytest.fixture(autouse=True)
def fresh():
    metrics.reset()
    obs.setup("", questions=False)  # no log files: the counters must work anyway
    yield
    metrics.reset()


def value(text, line_start):
    lines = [line for line in text.splitlines() if line.startswith(line_start)]
    assert lines, f"no line starting with {line_start!r}"
    return float(lines[0].rsplit(" ", 1)[1])


def test_events_become_counters_without_log_files():
    obs.emit("usage", "llm_call", **{"rag.call_kind": "answer", "gen_ai.request.model": "m",
                                     "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 10,
                                     "rag.usage.reasoning_tokens": 4, "cost_usd": 0.002})
    obs.emit("usage", "llm_call", **{"rag.call_kind": "planner", "gen_ai.request.model": "m",
                                     "gen_ai.usage.input_tokens": 50, "gen_ai.usage.output_tokens": 5, "cost_usd": 0.001})
    obs.emit("security", "rate_limited", client="abc", route="/v1/ask")
    obs.emit("metrics", "feedback", rating="up")
    text = metrics.render()
    assert value(text, 'rag_llm_tokens_total{direction="input"}') == 150
    assert value(text, 'rag_llm_tokens_total{direction="reasoning"}') == 4
    assert value(text, "rag_llm_cost_usd_total") == pytest.approx(0.003)
    assert value(text, 'rag_llm_calls_total{kind="planner",model="m"}') == 1
    assert value(text, 'rag_refusals_total{reason="rate_limited"}') == 1
    assert value(text, 'rag_feedback_total{rating="up"}') == 1
    assert "abc" not in text and "/v1/ask" not in text.split("rag_refusals_total")[-1]  # no client hashes


def test_every_metric_has_help_and_type_even_at_zero():
    text = metrics.render()
    for name in metrics.HELP:
        assert f"# HELP {name} " in text and f"# TYPE {name} counter" in text and f"\n{name} 0" in text


def test_label_values_are_escaped():
    obs.emit("metrics", "answer", status='odd "status"\\', **{"gen_ai.request.model": "m"})
    assert 'status="odd \\"status\\"\\\\"' in metrics.render()


def test_an_answer_shows_up_in_metrics(client, monkeypatch):  # noqa: F811
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 200
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert value(r.text, 'rag_answers_total{model="qwen-test",status="answered"}') == 1
    assert value(r.text, 'rag_http_requests_total{route="/v1/ask",status="200"}') == 1


def test_metrics_are_hidden_from_requests_through_a_public_proxy(client):  # noqa: F811
    """OVH's gateway and Caddy add X-Forwarded-For; the in-cluster scraper doesn't."""
    assert client.get("/metrics", headers={"X-Forwarded-For": "203.0.113.9"}).status_code == 404


def test_scrapes_stay_out_of_the_access_log():
    quiet = api._QuietMetrics()

    def record(path):
        return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                                 ("10.42.0.1:1", "GET", path, "1.1", 200), None)
    assert not quiet.filter(record("/metrics"))
    assert quiet.filter(record("/v1/health"))
