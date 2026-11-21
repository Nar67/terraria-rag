from types import SimpleNamespace

import pytest

import ask

from ask import MAX_ANSWER_TOKENS, MAX_THINKING_TOKENS, ThinkFilter, cited_numbers, max_answer_tokens, thinking_options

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
    (ask.REASONING_BUDGET + 50, [], True, True, True),                # looping reasoning: stopped and forced
    (ask.REASONING_BUDGET + 50, [], False, False, True),              # reasoning off: no budget, but no answer either
    (10, [], True, False, True),                                      # reasoning ended with no answer (§45)
])
def test_reasoning_budget(monkeypatch, reasoning_pieces, answer, think, forced, resumed):
    """A model that reasons past the budget gets stopped and made to answer
    (8 of 92 answers were empty without this); one that ends its turn after
    reasoning, with no answer, is asked for the answer."""
    calls = []

    def fake_finish(model, messages, reasoning, on_answer, temperature=None, seed=None, close=ask.EARLY_STOP):
        calls.append((reasoning, close))
        on_answer("Forced answer [1].")
        return False

    monkeypatch.setattr(ask, "finish_after_reasoning", fake_finish)
    stream = FakeStream(["x"] * reasoning_pieces, answer)
    result = ask.generate(fake_client(stream), "m", [], think)
    assert result["budget_forced"] is forced
    assert stream.closed is forced
    assert result["answer"] == ("Forced answer [1]." if resumed else "".join(answer))
    if forced:
        assert len(calls[0][0]) == ask.REASONING_BUDGET  # continues from exactly the reasoning so far
        assert calls[0][1] == ask.EARLY_STOP
    elif resumed:
        assert calls[0] == ("x" * reasoning_pieces, ask.END_THINK)  # plain close, no "limited time" sentence


def test_chatml_matches_qwen_format():
    messages = [{"role": "system", "content": "Rules."}, {"role": "user", "content": "Q?"}]
    assert ask.chatml(messages) == "<|im_start|>system\nRules.<|im_end|>\n<|im_start|>user\nQ?<|im_end|>\n"


@pytest.mark.parametrize("env, think, model", [
    (None, None, ask.THINK_MODEL),    # server default reasons: sampling model
    (None, True, ask.THINK_MODEL),
    (None, False, ask.ANSWER_MODEL),  # no reasoning: deterministic model
    ("my-model", True, "my-model"),   # RAG_LLM_MODEL always wins
])
def test_model_for(monkeypatch, env, think, model):
    """Reasoning at temperature 0 looped on up to a third of the questions."""
    monkeypatch.setattr(ask, "LLM_MODEL", env)
    assert ask.model_for(think) == model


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
    assert ask.is_lookup(results) is lookup
    assert ("facts\" answers" in ask.build_messages("q", [], lookup)[0]["content"]) is lookup


def test_lookup_sources_drop_the_repeated_infobox():
    results = [
        {"id": "facts:drops:King Slime", "kind": "facts", "title": "King Slime", "text": "King Slime > drops"},
        {"id": "King Slime#1", "kind": "content", "title": "King Slime", "text": "Infobox: King Slime\n[Drops]\n- Royal Delight"},
        {"id": "Guide#1", "kind": "content", "title": "Guide : King Slime strategies", "text": "Infobox\n[Drops]\n- Solidifier"},
        {"id": "King Slime#2", "kind": "content", "title": "King Slime", "text": "King Slime > Tips"},
        {"id": "Slimes#1", "kind": "content", "title": "Slimes", "text": "[Drops]\n- Gel"},  # another page: kept
    ]
    assert [r["id"] for r in ask.lookup_sources(results)] == ["facts:drops:King Slime", "King Slime#2", "Slimes#1"]
