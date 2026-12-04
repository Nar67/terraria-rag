import pytest

from terraria_rag.citecheck import cited_sentences, corrected_share


def test_cited_sentences():
    answer = ("King Slime drops the Royal Gel in Expert Mode [1]. It has no citation here at all.\n"
              "- Slime Staff: rare drop from slimes [2][3]\n- Short [1]\n- Bad source number for this one [9]")
    assert cited_sentences(answer, 3) == [
        ("King Slime drops the Royal Gel in Expert Mode [1].", [1]),
        ("- Slime Staff: rare drop from slimes [2][3]", [2, 3]),
    ]


@pytest.mark.parametrize("observed, sens, spec, expected", [
    (0.85, 1.0, 1.0, 0.85),          # a perfect checker: no correction
    (0.75, 0.85, 0.67, 0.81),        # misses good ones: the true share is higher
    (0.10, 0.85, 0.67, 0.0),         # clipped at 0
    (0.80, 0.5, 0.5, None),          # no better than chance: no estimate
])
def test_corrected_share(observed, sens, spec, expected):
    got = corrected_share(observed, sens, spec)
    assert got == expected if expected is None else got == pytest.approx(expected, abs=0.01)


from types import SimpleNamespace  # noqa: E402

from terraria_rag import citecheck  # noqa: E402

SOURCES = [{"kind": "content", "url": "u", "text": "King Slime\nKing Slime drops the Royal Gel."}]
GOOD = '{"quote": "King Slime drops the Royal Gel.", "missing": "none", "verdict": "supported"}'


class FakeClient:
    """Replies in turn with (finish_reason, content); records each request."""
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = self.completions = self

    def create(self, **request):
        self.requests.append(request)
        finish, content = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))])


@pytest.mark.parametrize("replies, verdict, calls", [
    ([("stop", GOOD)], "supported", 1),
    ([("length", '{"quote": "King King King'), ("stop", GOOD)], "supported", 2),   # cut off: retried once
    ([("length", "{"), ("stop", "not json")], "error", 2),                          # no valid verdict: error, no crash
])
def test_check_retries_a_cut_off_verdict(replies, verdict, calls):
    client = FakeClient(replies)
    v = citecheck.check(client, "m", "King Slime drops the Royal Gel [1].", SOURCES)
    assert v["verdict"] == verdict and len(client.requests) == calls
    if calls == 2:
        assert client.requests[1]["temperature"] == citecheck_retry_temperature()


def citecheck_retry_temperature():
    from terraria_rag.judge import RETRY_TEMPERATURE
    return RETRY_TEMPERATURE
