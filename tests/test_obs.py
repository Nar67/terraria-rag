"""Structured logs (obs.py, DEVLOG F.28 / §107): the streams, privacy, rotation, usage metering."""
import datetime as dt
import json
import logging
from types import SimpleNamespace

import pytest

from terraria_rag import api
from terraria_rag import llm
from terraria_rag import obs
from test_api import RESULTS, answer_with, client  # noqa: F401  (pytest fixture)


def read(directory, stream):
    path = directory / f"{stream}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def logs(tmp_path):
    obs.setup(tmp_path, questions=False)
    yield tmp_path
    obs.setup("", questions=False)  # back to silent streams


def test_streams_are_silent_without_a_directory(tmp_path):
    obs.setup("", questions=False)
    obs.emit("metrics", "x", a=1)
    assert not obs.enabled("metrics") and list(tmp_path.iterdir()) == []


def test_every_line_has_the_schema_fields(logs):
    obs.new_request_id()
    obs.emit("metrics", "answer", status="answered")
    (line,) = read(logs, "metrics")
    assert line["v"] == obs.SCHEMA and line["stream"] == "metrics" and line["event"] == "answer"
    assert line["request_id"] == obs.request_id.get() and dt.datetime.fromisoformat(line["ts"])


def test_questions_are_off_unless_asked_for(logs, tmp_path):
    obs.emit("questions", "question", question="how do I...")
    assert read(logs, "questions") == []
    obs.setup(tmp_path, questions=True)
    obs.emit("questions", "question", question="how do I...")
    assert read(logs, "questions")[0]["question"] == "how do I..."


def test_rag_warnings_go_to_the_app_stream(logs):
    logging.getLogger("rag.api").warning("model server: down")
    logging.getLogger("rag.api").info("not this one")
    (line,) = read(logs, "app")
    assert line["event"] == "log" and line["level"] == "WARNING" and line["message"] == "model server: down"


def test_ip_hash_is_stable_within_a_day_and_never_the_ip():
    day1 = dt.datetime(2026, 12, 4, 10, tzinfo=dt.UTC)
    a, b = obs.ip_hash("203.0.113.9", day1), obs.ip_hash("203.0.113.9", day1 + dt.timedelta(hours=5))
    assert a == b and len(a) == 12 and "203" not in a
    assert obs.ip_hash("203.0.113.9", day1 + dt.timedelta(days=1)) != a  # a new salt every day
    assert obs.ip_hash("198.51.100.1", day1) != a


def test_rotation_deletes_files_past_the_retention(tmp_path):
    """Retention is something to check, not assume (F.28)."""
    handler = obs._file_handler(tmp_path, "security")
    keep = obs.RETENTION["security"]
    for n in range(keep + 5):
        day = dt.date(2026, 1, 1) + dt.timedelta(days=n)
        (tmp_path / f"security.jsonl.{day.isoformat()}").write_text("{}\n")
    handler.doRollover()
    handler.close()
    assert len(list(tmp_path.glob("security.jsonl.*"))) == keep


def test_an_answer_logs_metrics_and_retrieval_steps_without_the_question(client, logs, monkeypatch):  # noqa: F811
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    question = "What does King Slime drop to a secret person?"
    r = client.post("/v1/ask", json={"question": question})
    rid = r.headers["X-Request-ID"]
    assert r.json()["request_id"] == rid
    metrics = read(logs, "metrics")
    answer = next(m for m in metrics if m["event"] == "answer")
    http = next(m for m in metrics if m["event"] == "http")
    assert answer["request_id"] == http["request_id"] == rid
    assert http["route"] == "/v1/ask" and http["status"] == 200
    assert answer["gen_ai.request.model"] == "qwen-test" and answer["status"] in ("answered", "partial")
    assert answer["steps"][0]["chunks"] == [r_["id"] for r_ in RESULTS]
    for stream in ("metrics", "app", "security", "usage"):  # the question is personal data
        assert "secret person" not in (logs / f"{stream}.jsonl").read_text() if (logs / f"{stream}.jsonl").exists() else True


def test_refusals_go_to_security_with_a_hashed_client(client, logs, monkeypatch):  # noqa: F811
    answer_with(monkeypatch, "x")
    monkeypatch.setattr(api, "ASK_LIMIT", api.RateLimit("1/3600"))
    client.post("/v1/ask", json={"question": "What does King Slime drop?"})
    assert client.post("/v1/ask", json={"question": "What does King Slime drop?"}).status_code == 429
    (event,) = [e for e in read(logs, "security") if e["event"] == "rate_limited"]
    assert event["route"] == "/v1/ask" and len(event["client"]) == 12
    assert "testclient" not in json.dumps(read(logs, "security"))  # the raw client address never appears


def test_feedback_is_logged_against_the_answer(client, logs):  # noqa: F811
    r = client.post("/v1/feedback", json={"request_id": "0123456789abcdef", "rating": "down", "reason": "wrong"})
    assert r.status_code == 200
    (event,) = [e for e in read(logs, "metrics") if e["event"] == "feedback"]
    assert event["answer_request_id"] == "0123456789abcdef" and event["rating"] == "down"
    assert client.post("/v1/feedback", json={"request_id": "nope", "rating": "up"}).status_code == 422


def test_logstats_summarizes_a_day(client, logs, monkeypatch):  # noqa: F811
    import importlib.util
    spec = importlib.util.spec_from_file_location("logstats", "scripts/logstats.py")
    logstats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(logstats)
    answer_with(monkeypatch, "King Slime drops the Royal Gel [1].")
    rid = client.post("/v1/ask", json={"question": "What does King Slime drop?"}).json()["request_id"]
    client.post("/v1/feedback", json={"request_id": rid, "rating": "up"})
    obs.emit("usage", "llm_call", **{"gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 10,
                                     "cost_usd": 0.002})
    (day,) = logstats.summarize(logs).values()
    assert day["answers"] == 1 and day["requests"] == 2 and day["feedback_up"] == 1
    assert day["tokens_in"] == 100 and day["cost_usd"] == 0.002 and day["cost_per_answer_usd"] == 0.002


def _fake_openai(reply=None, events=None):
    calls = []

    def create(**kw):
        calls.append(kw)
        return iter(events) if kw.get("stream") else reply
    completions = SimpleNamespace(create=create)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), calls


def test_every_model_call_is_metered_with_cost(logs, monkeypatch):
    monkeypatch.setattr(obs, "_prices", {"_loaded": True, "m": (0.2e-6, 1.33e-6)})
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=40))
    reply = SimpleNamespace(usage=usage, choices=[SimpleNamespace(finish_reason="stop")])
    client, calls = _fake_openai(reply=reply)
    llm.meter(client)
    client.chat.completions.create(model="m", messages=[], tools=[{}])
    (line,) = read(logs, "usage")
    assert line["rag.call_kind"] == "planner" and line["gen_ai.usage.input_tokens"] == 1000
    assert line["rag.usage.reasoning_tokens"] == 40 and line["cost_usd"] == pytest.approx(0.000333)
    assert line["gen_ai.response.finish_reasons"] == ["stop"]
    assert llm.LLM_KEY not in json.dumps(line) or llm.LLM_KEY == "none"


def test_streamed_calls_ask_for_usage_and_record_once(logs, monkeypatch):
    monkeypatch.setattr(obs, "_prices", {"_loaded": True})
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=5, completion_tokens_details=None)
    events = [SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")], usage=None),
              SimpleNamespace(choices=[], usage=usage)]
    client, calls = _fake_openai(events=events)
    llm.meter(client)
    stream = client.chat.completions.create(model="m", messages=[], stream=True)
    assert calls[0]["stream_options"] == {"include_usage": True}
    list(stream)
    stream.close = lambda: None  # a caller closing after the end must not record twice
    (line,) = read(logs, "usage")
    assert line["rag.call_kind"] == "answer" and line["gen_ai.usage.output_tokens"] == 5 and line["complete"]
    assert line["cost_usd"] is None  # no price for this model
