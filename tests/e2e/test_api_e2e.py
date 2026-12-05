"""Backend end-to-end tests (DEVLOG §109): the real API in its own process, on a
real (demo) index, with the agent loop, talking HTTP to a fake model server
that behaves like OVH's OpenAI-compatible endpoint. They check what unit
tests can't: the pieces wired together, the requests the model server really
receives, the streamed events, the limits, and the logs on disk.
"""
import json
import time

QUESTION = "How do I summon the Eye of Cthulhu?"


def sse(raw):
    """[(event, data)] from a text/event-stream body."""
    events = []
    for block in raw.decode().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def wait_for(fn, timeout=10):
    """Poll until fn() is truthy (log lines are written when a request ends)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := fn():
            return value
        time.sleep(0.1)
    return fn()


def answers_for(api, rid):
    return [e for e in api.log("metrics") if e["event"] == "answer" and e["request_id"] == rid]


def test_health_is_public_and_short(api):
    status, headers, body = api.get("/v1/health")
    health = json.loads(body)
    assert status == 200 and health["status"] == "ok" and health["model_server"] == {"ok": True}
    assert health["index"]["chunks"] > 0
    assert "url" not in json.dumps(health)  # public mode: no model server details
    assert headers["Content-Security-Policy"].startswith("default-src 'self'")
    assert headers["X-Request-ID"]


def test_streamed_agent_answer_end_to_end(api, fake_llm):
    """Question → first search → the agent's planner calls `search` → the
    filter keeps the excerpts → the answer streams with a citation."""
    status, headers, body = api.post("/v1/ask/stream", {"question": QUESTION})
    assert status == 200 and headers["Content-Type"].startswith("text/event-stream")
    events = sse(body)
    kinds = [e for e, _ in events]
    assert kinds[0] == "search" and kinds[-2:] == ["done", "followups"]
    assert kinds.index("sources") < kinds.index("reasoning") < kinds.index("answer")
    assert events[0][1]["query"] == "Suspicious Looking Eye"  # the planner's search ran on the real index
    done = events[-2][1]
    streamed = "".join(d["text"] for e, d in events if e == "answer").strip()
    assert done["answer"] == streamed and done["answer"].endswith("[1].")
    assert done["status"] == "answered" and done["sources"][0]["cited"]
    assert done["sources"][0]["title"] in done["answer"]  # it cites a page the index really returned
    assert done["model"] == "fake-model" and done["searches"] == ["Suspicious Looking Eye"]
    assert done["request_id"] == headers["X-Request-ID"]


def test_the_model_server_gets_only_standard_openai_fields(api, fake_llm):
    """OVH answers 400 to chat_template_kwargs and top_k (§100): with
    RAG_LLM_STRICT the app must never send them, and streams ask for usage."""
    api.post("/v1/ask", {"question": QUESTION})
    requests = fake_llm.chat_requests()
    assert requests
    for r in requests:
        assert "chat_template_kwargs" not in r and "top_k" not in r and "min_p" not in r
        assert r["model"] == "fake-model"
    planner = [r for r in requests if r.get("tools")]
    assert planner and all(r["reasoning_effort"] == "none" and r["temperature"] == 0 for r in planner)
    streams = [r for r in requests if r.get("stream")]
    assert streams and all(r["stream_options"] == {"include_usage": True} for r in streams)
    assert any(r.get("presence_penalty") == 1.5 for r in streams)  # the reasoning answer's sampling


def test_logs_follow_one_answer_across_streams(api):
    status, headers, body = api.post("/v1/ask", {"question": "What summons the Eye of Cthulhu at night?"})
    assert status == 200
    rid = headers["X-Request-ID"]
    (answer,) = wait_for(lambda: answers_for(api, rid))
    assert answer["gen_ai.request.model"] == "fake-model" and answer["status"] == "answered"
    first, agent_search = answer["steps"]  # the question's own search + the planner's search
    assert first["chunks"] and len(first["scores"]) == len(first["chunks"]) and first["facts"] >= 1
    # the planner's search may find only excerpts already seen: logged as an empty step
    assert agent_search["empty"] == (not agent_search["chunks"])
    assert answer["first_token_s"] is not None and answer["duration_s"] >= answer["first_token_s"]
    calls = [c for c in api.log("usage") if c["request_id"] == rid]
    kinds = {c["rag.call_kind"] for c in calls}
    assert {"planner", "answer"} <= kinds
    assert all(c["cost_usd"] is not None and c["cost_usd"] > 0 for c in calls)  # prices from the server's /v1/models
    # the http line is written when the response ends, after the answer line
    # (and after the follow-ups call), so wait for it too
    http = wait_for(lambda: [e for e in api.log("metrics") if e["event"] == "http" and e["request_id"] == rid])
    assert http and http[0]["route"] == "/v1/ask" and http[0]["status"] == 200
    every_line = "".join(json.dumps(e) for s in ("app", "metrics", "usage", "security") for e in api.log(s))
    assert "summons the Eye" not in every_line  # the question is personal data: not logged by default


def test_feedback_is_linked_to_its_answer(api):
    _, headers, _ = api.post("/v1/ask", {"question": QUESTION})
    rid = headers["X-Request-ID"]
    status, _, _ = api.post("/v1/feedback", {"request_id": rid, "rating": "down", "reason": "incomplete"})
    assert status == 200
    feedback = wait_for(lambda: [e for e in api.log("metrics") if e["event"] == "feedback" and e["answer_request_id"] == rid])
    assert feedback[0]["rating"] == "down" and feedback[0]["reason"] == "incomplete"
    assert api.post("/v1/feedback", {"request_id": rid, "rating": "meh"})[0] == 422


def test_reasoning_cut_off_is_retried_without_reasoning(api):
    """No reasoning budget off Ollama (§105): reasoning that hits the cap with
    no answer gets one retry without reasoning."""
    status, headers, body = api.post("/v1/ask", {"question": f"e2e:empty {QUESTION}"})
    assert status == 200 and json.loads(body)["answer"].endswith("[1].")
    rid = headers["X-Request-ID"]
    (answer,) = wait_for(lambda: answers_for(api, rid))
    assert answer["retried_without_reasoning"] is True
    assert "retry" in {c["rag.call_kind"] for c in api.log("usage") if c["request_id"] == rid}


def test_model_outage_is_a_generic_503(api):
    status, _, body = api.post("/v1/ask", {"question": f"e2e:outage {QUESTION}"})
    assert status == 503
    assert json.loads(body)["detail"] == "the model server is unavailable; try again later"  # no internals (§93)
    assert wait_for(lambda: [e for e in api.log("security") if e["event"] == "model_error"])


def test_streamed_model_outage_ends_with_an_error_event(api):
    status, _, body = api.post("/v1/ask/stream", {"question": f"e2e:outage {QUESTION}"})
    events = sse(body)
    assert status == 200 and events[-1] == ("error", {"status": 503, "detail": "the model server is unavailable; try again later"})


def test_metrics_count_real_answers_and_hide_from_proxied_requests(api):
    api.post("/v1/ask", {"question": QUESTION})
    status, headers, body = api.get("/metrics")
    text = body.decode()
    assert status == 200 and headers["Content-Type"].startswith("text/plain")
    answered = [line for line in text.splitlines() if line.startswith('rag_answers_total{model="fake-model",status="answered"}')]
    assert answered and float(answered[0].split()[-1]) >= 1
    cost = [line for line in text.splitlines() if line.startswith("rag_llm_cost_usd_total ")]
    assert float(cost[0].split()[-1]) > 0  # priced from the fake server's /v1/models
    import urllib.error
    import urllib.request
    request = urllib.request.Request(api.url + "/metrics", headers={"X-Forwarded-For": "203.0.113.9"})
    try:
        urllib.request.urlopen(request, timeout=10)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    assert code == 404


def test_streamed_answer_ends_with_followups_from_the_model(api, fake_llm):
    status, _, body = api.post("/v1/ask/stream", {"question": QUESTION})
    events = sse(body)
    assert status == 200 and [e for e, _ in events][-2:] == ["done", "followups"]
    assert events[-1][1] == {"questions": ["Where do I find a Lens?", "What drops the Suspicious Looking Eye?"]}
    asks = [r for r in fake_llm.chat_requests() if "suggest follow-up questions" in r["messages"][0]["content"]]
    assert asks and asks[-1]["temperature"] == 0 and asks[-1]["reasoning_effort"] == "none"
    calls = wait_for(lambda: [e for e in api.log("usage") if e["rag.call_kind"] == "followups"])
    assert calls and calls[-1]["gen_ai.usage.input_tokens"] is not None  # metered like every call


def test_search_needs_no_model(api, fake_llm):
    before = len(fake_llm.chat_requests())
    status, _, body = api.post("/v1/search", {"question": QUESTION, "k": 5})
    result = json.loads(body)
    assert status == 200 and 0 < len(result["sources"]) <= 5 + 2  # + fact sources
    assert len(fake_llm.chat_requests()) == before


def test_public_mode_hides_the_docs(api):
    status, _, _ = api.post("/v1/feedback", {"request_id": "0" * 16, "rating": "up"})
    assert status == 200
    for path in ("/docs", "/openapi.json"):
        try:
            code = api.get(path)[0]
        except Exception as e:  # urllib raises on 404
            code = getattr(e, "code", None)
        assert code == 404


def test_per_ip_limit(start_api):
    limited = start_api(RAG_ASK_LIMIT="1/3600")
    assert limited.post("/v1/ask", {"question": QUESTION})[0] == 200
    status, headers, body = limited.post("/v1/ask/stream", {"question": QUESTION})
    assert status == 429 and int(headers["Retry-After"]) > 3500 and "too many questions" in json.loads(body)["detail"]
    (event,) = wait_for(lambda: [e for e in limited.log("security") if e["event"] == "rate_limited"])
    assert len(event["client"]) == 12 and "127.0.0.1" not in json.dumps(event)  # hashed, never the IP


def test_daily_cap(start_api):
    capped = start_api(RAG_DAILY_ANSWERS="1")
    assert capped.post("/v1/ask", {"question": QUESTION})[0] == 200
    status, headers, body = capped.post("/v1/ask", {"question": QUESTION})
    assert status == 503 and "daily question limit" in json.loads(body)["detail"]
    assert wait_for(lambda: [e for e in capped.log("security") if e["event"] == "daily_cap"])


def test_questions_are_logged_only_when_asked_for(start_api):
    opted_in = start_api(RAG_LOG_QUESTIONS="1")
    _, headers, _ = opted_in.post("/v1/ask", {"question": QUESTION})
    (line,) = wait_for(lambda: [e for e in opted_in.log("questions") if e["request_id"] == headers["X-Request-ID"]])
    assert line["question"] == QUESTION and line["searches"] == ["Suspicious Looking Eye"]
