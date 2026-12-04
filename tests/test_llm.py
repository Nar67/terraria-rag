from types import SimpleNamespace

import pytest

from terraria_rag import llm
from terraria_rag import pipeline
from terraria_rag.llm import MAX_ANSWER_TOKENS, MAX_THINKING_TOKENS, ThinkFilter, max_answer_tokens, thinking_options
from terraria_rag.signals import cited_numbers

STREAM = "<think>plan: cite [2]</think>Answer [2] uses a < sign and <b>tag</b>."


@pytest.mark.parametrize("piece_size", [1, 2, 3, 7, 100])
def test_think_filter_handles_tags_split_across_pieces(piece_size):
    """Streamed text arrives in arbitrary pieces; a tag split over two pieces
    once made the whole answer disappear into the reasoning."""
    reasoning, answer = [], []
    f = ThinkFilter(reasoning.append, answer.append)
    for i in range(0, len(STREAM), piece_size):
        f.feed(STREAM[i:i + piece_size])
    f.flush()
    assert "".join(reasoning) == "plan: cite [2]"
    assert "".join(answer) == "Answer [2] uses a < sign and <b>tag</b>."


@pytest.mark.parametrize("answer, count, cited", [
    ("Use a Suspicious Looking Eye [2][6] at night [2].", 8, [2, 6]),
    ("Out of range [9] and [0] are ignored [3].", 8, [3]),
    ("No citations at all.", 8, []),
])
def test_cited_numbers(answer, count, cited):
    assert cited_numbers(answer, count) == cited


@pytest.mark.parametrize("think, options", [
    (None, {}),
    (True, {"chat_template_kwargs": {"enable_thinking": True}}),
    # Ollama only honours reasoning_effort, so --no-think sends both switches
    (False, {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}),
])
def test_thinking_options(think, options):
    assert thinking_options(think) == options


@pytest.mark.parametrize("think", [None, True, False])
def test_request_options_unchanged_for_ollama(monkeypatch, think):
    """Ollama gets exactly the old request: the Modelfile does the sampling, so
    runs against the baseline stay comparable."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: True)
    assert llm.request_options(think) == {"extra_body": thinking_options(think) or None}
    assert llm.request_options(think, 0.3, seed=42) == {
        "extra_body": thinking_options(think) or None, "temperature": 0.3, "seed": 42}


def test_request_options_strict_server_gets_only_openai_fields(monkeypatch):
    """OVH AI Endpoints answers 400 to chat_template_kwargs and top_k (F.27)."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: False)
    monkeypatch.setattr(llm, "LLM_STRICT", True)
    assert llm.request_options(False) == {"temperature": 0, "top_p": 0.95, "reasoning_effort": "none",
                                          "extra_body": None}
    assert llm.request_options(True) == {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.5,
                                         "extra_body": None}
    # an explicit temperature/seed (judge retry, eval --temperature) wins
    assert llm.request_options(False, 0.3, seed=0)["temperature"] == 0.3
    # gpt-oss can't switch reasoning off: its "no thinking" is "low"
    monkeypatch.setattr(llm, "NO_THINK_EFFORT", "low")
    assert llm.request_options(False)["reasoning_effort"] == "low"


def test_request_options_other_server_gets_modelfile_sampling(monkeypatch):
    """llama.cpp and the like: the Modelfile's sampling plus the template switch."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: False)
    monkeypatch.setattr(llm, "LLM_STRICT", False)
    options = llm.request_options(True)
    assert options["temperature"] == 1.0 and options["presence_penalty"] == 1.5
    assert options["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20, "min_p": 0}
    assert llm.request_options(False)["extra_body"]["top_k"] == 20


@pytest.mark.parametrize("think, cap", [
    (False, MAX_ANSWER_TOKENS),
    (True, MAX_THINKING_TOKENS),
    (None, MAX_THINKING_TOKENS),  # server default: Qwen3.5 reasons, so leave room for it
])
def test_every_answer_is_capped(think, cap):
    """A request without a cap once generated 29k tokens and froze the PC."""
    assert max_answer_tokens(think) == cap <= 4096


class FakeStream:
    """Stands in for the OpenAI client's streamed chat completion."""
    def __init__(self, reasoning, answer, finish=None):
        self.pieces = [("reasoning", t) for t in reasoning] + [("content", t) for t in answer]
        self.finish, self.closed = finish, False

    def __iter__(self):
        for n, (kind, text) in enumerate(self.pieces):
            if self.closed:
                return
            last = n == len(self.pieces) - 1
            delta = SimpleNamespace(content=text if kind == "content" else None,
                                    reasoning=text if kind == "reasoning" else None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=self.finish if last else None)])

    def close(self):
        self.closed = True


def fake_client(stream):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: stream)))


@pytest.mark.parametrize("reasoning_pieces, answer, think, forced, resumed", [
    (10, ["Use a Suspicious Looking Eye [2]."], True, False, False),  # short reasoning: untouched
    (llm.REASONING_BUDGET + 50, [], True, True, True),                # looping reasoning: stopped and forced
    (llm.REASONING_BUDGET + 50, [], False, False, True),              # reasoning off: no budget, but no answer either
    (10, [], True, False, True),                                      # reasoning ended with no answer (§45)
])
def test_reasoning_budget(monkeypatch, reasoning_pieces, answer, think, forced, resumed):
    """A model that reasons past the budget gets stopped and made to answer
    (8 of 92 answers were empty without this); one that ends its turn after
    reasoning, with no answer, is asked for the answer."""
    calls = []

    def fake_finish(model, messages, reasoning, on_answer, temperature=None, seed=None, close=llm.EARLY_STOP):
        calls.append((reasoning, close))
        on_answer("Forced answer [1].")
        return False

    monkeypatch.setattr(llm, "finish_after_reasoning", fake_finish)
    monkeypatch.setattr(llm, "server_is_ollama", lambda: True)
    stream = FakeStream(["x"] * reasoning_pieces, answer)
    result = llm.generate(fake_client(stream), "m", [], think)
    assert result["budget_forced"] is forced
    assert stream.closed is forced
    assert result["answer"] == ("Forced answer [1]." if resumed else "".join(answer))
    if forced:
        assert len(calls[0][0]) == llm.REASONING_BUDGET  # continues from exactly the reasoning so far
        assert calls[0][1] == llm.EARLY_STOP
    elif resumed:
        assert calls[0] == ("x" * reasoning_pieces, llm.END_THINK)  # plain close, no "limited time" sentence


def test_chatml_matches_qwen_format():
    messages = [{"role": "system", "content": "Rules."}, {"role": "user", "content": "Q?"}]
    assert llm.chatml(messages) == "<|im_start|>system\nRules.<|im_end|>\n<|im_start|>user\nQ?<|im_end|>\n"


@pytest.mark.parametrize("env, think, model", [
    (None, None, llm.THINK_MODEL),    # server default reasons: sampling model
    (None, True, llm.THINK_MODEL),
    (None, False, llm.ANSWER_MODEL),  # no reasoning: deterministic model
    ("my-model", True, "my-model"),   # RAG_LLM_MODEL always wins
])
def test_model_for(monkeypatch, env, think, model):
    """Reasoning at temperature 0 looped on up to a third of the questions."""
    monkeypatch.setattr(llm, "LLM_MODEL", env)
    assert llm.model_for(think) == model


@pytest.mark.parametrize("ids, lookup", [
    (["facts:drops:King Slime", "King Slime#ab12"], True),
    (["facts:stats:Plantera"], True),
    (["facts:recipe:Terra Blade"], False),                                   # recipes keep reasoning
    (["facts:stats:Plantera", "facts:recipe:Terra Blade"], False),
    (["facts:drops:Queen Slime", "facts:progression:Queen Slime"], False),  # not a plain lookup
    (["facts:conditions:Nurse"], False),
    (["King Slime#ab12"], False),                                            # no fact source at all
])
def test_is_lookup(ids, lookup):
    results = [{"id": i, "kind": "facts" if i.startswith("facts:") else "content"} for i in ids]
    assert pipeline.is_lookup(results) is lookup
    assert ("facts\" answers" in pipeline.build_messages("q", [], lookup)[0]["content"]) is lookup


def test_lookup_sources_drop_the_repeated_infobox():
    results = [
        {"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "text": "King Slime > drops"},
        {"id": "King Slime#1", "kind": "content", "title": "King Slime", "text": "Infobox: King Slime\n[Drops]\n- Royal Delight"},
        {"id": "Guide#1", "kind": "content", "title": "Guide : King Slime strategies", "text": "Infobox\n[Drops]\n- Solidifier"},
        {"id": "King Slime#2", "kind": "content", "title": "King Slime", "text": "King Slime > Tips"},
        {"id": "Slimes#1", "kind": "content", "title": "Slimes", "text": "[Drops]\n- Gel"},  # another page: kept
    ]
    assert [r["id"] for r in pipeline.lookup_sources(results)] == ["facts:drops:King Slime", "King Slime#2", "Slimes#1"]


def test_no_budget_without_ollama(monkeypatch):
    """Finishing after the reasoning needs Ollama's raw API: elsewhere the
    reasoning runs on (only the output cap stops it) instead of being cut
    with no way to get an answer (§68)."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: False)
    monkeypatch.setattr(llm, "finish_after_reasoning", lambda *a, **kw: pytest.fail("needs Ollama"))
    stream = FakeStream(["x"] * (llm.REASONING_BUDGET + 50), ["Answer [1]."])
    result = llm.generate(fake_client(stream), "m", [], True)
    assert result == {"answer": "Answer [1].", "cut_off": False, "budget_forced": False,
                      "retried_without_reasoning": False}
    assert not stream.closed


def test_empty_answer_after_reasoning_is_retried_without_reasoning(monkeypatch):
    """Off Ollama, reasoning that runs to the output cap leaves no answer
    (ftw-seed on OVH, §105): one retry without reasoning gives one."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: False)
    monkeypatch.setattr(llm, "LLM_STRICT", True)
    streams = [FakeStream(["thinking"] * 5, [], finish="length"), FakeStream([], ["Answer [1]."])]
    requests = []

    def create(**kw):
        requests.append(kw)
        return streams.pop(0)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    shown = []
    result = llm.generate(client, "m", [], True, seed=42, on_answer=shown.append)
    assert result["answer"] == "Answer [1]." and result["retried_without_reasoning"] is True
    assert "".join(shown) == "Answer [1]."
    assert requests[1]["reasoning_effort"] == "none" and requests[1]["seed"] == 42
    assert requests[1]["max_tokens"] == MAX_ANSWER_TOKENS


def test_no_retry_when_reasoning_was_off(monkeypatch):
    monkeypatch.setattr(llm, "server_is_ollama", lambda: False)
    calls = []

    def create(**kw):
        calls.append(kw)
        return FakeStream([], [], finish="length")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.generate(client, "m", [], False)["retried_without_reasoning"] is False
    assert len(calls) == 1


class FakeSearcher:
    def __init__(self):
        self.calls = []

    def search(self, question, **kw):
        self.calls.append(kw)
        return [{"id": "King Slime#1", "kind": "content", "title": "King Slime", "text": "Infobox\n[Drops]\n- Gel"},
                {"id": "Slimes#1", "kind": "content", "title": "Slimes", "text": "Slimes"}]


class FakeBook:
    def for_question(self, question):
        return [{"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "text": "drops"}]


def test_retrieve_puts_fact_sources_first_and_passes_the_knobs():
    searcher = FakeSearcher()
    results, trace = pipeline.retrieve("King Slime drops?", searcher, FakeBook(), k=5, mode="bm25", dedup=0)
    assert [r["id"] for r in results] == ["facts:drops:King Slime", "King Slime#1", "Slimes#1"] and trace is None
    assert searcher.calls == [{"k": 5, "mode": "bm25", "history": None, "dedup": 0}]


@pytest.mark.parametrize("fast, think, lookup", [(True, None, True), (True, False, True), (True, True, False),
                                                 (False, None, False)])
def test_for_model(fast, think, lookup):
    results, _ = pipeline.retrieve("King Slime drops?", FakeSearcher(), FakeBook())
    sources, got = pipeline.for_model(results, fast, think)
    assert got is lookup
    # a lookup drops King Slime's own infobox chunk, which repeats the fact source
    assert [r["id"] for r in sources] == (["facts:drops:King Slime", "Slimes#1"] if lookup else [r["id"] for r in results])


def test_a_callback_that_gives_up_closes_the_model_stream(monkeypatch):
    """The API's streamed answer raises from a callback once its client is
    gone (§93): the model server's stream must be closed so it stops too."""
    monkeypatch.setattr(llm, "server_is_ollama", lambda: True)
    stream = FakeStream([], ["one ", "two ", "three"])
    seen = []

    def on_answer(text):
        seen.append(text)
        raise KeyboardInterrupt  # any exception, even a BaseException

    with pytest.raises(KeyboardInterrupt):
        llm.generate(fake_client(stream), "m", [], False, on_answer=on_answer)
    assert stream.closed and seen == ["one "]
