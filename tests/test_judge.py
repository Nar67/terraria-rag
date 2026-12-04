import json
from types import SimpleNamespace

import pytest

from terraria_rag.judge import RETRY_TEMPERATURE, judge_one, quote_in, score

SOURCES = [{"text": "\n".join([
    "Guide : Crafting a Shellphone > Goblin Tech",
    "- Stopwatch: Buy from Traveling Merchant (see above for tips).",
    "- DPS Meter: Buy from Traveling Merchant (see above for tips).",
    "- Metal Detector: Create a long tunnel in an Ice biome.",
    "Once you are satisfied, head to the underworld. Kill a Voodoo Demon to get a Guide Voodoo Doll.",
    "- Defeat Skeletron in order to access the Dungeon enemies and drop the Tally Counter.",
])}]


@pytest.mark.parametrize("quote, found", [
    # real support, quoted exactly, condensed from a list, or lightly paraphrased
    ("Kill a Voodoo Demon to get a Guide Voodoo Doll.", True),
    ("Goblin Tech: Stopwatch, DPS Meter, Metal Detector", True),
    ("Stopwatch: Buy from Traveling Merchant (see above for tips).\nDPS Meter: Buy from Traveling Merchant (see above for tips).", True),
    ("Tally Counter: Drop from Dungeon enemies (post-Skeletron)", True),
    # a list's heading joined to an item more than QUOTE_WINDOW lines below it
    ("Guide : Crafting a Shellphone > Goblin Tech: - Defeat Skeletron in order to access the Dungeon enemies.", True),
    # invented or misplaced support must fail
    ("Kill a Voodoo Demon in the Jungle Temple", False),
    ("Crafting the True Excalibur requires the Excalibur and 24 Chlorophyte Bars.", False),
    ("Stopwatch costs 5 Gold from the Traveling Merchant.", False),  # a number not in the excerpts
    ("", False),
])
def test_quote_in(quote, found):
    assert quote_in(quote, SOURCES) is found


def claim(verdict, differences="none", quote="Kill a Voodoo Demon to get a Guide Voodoo Doll."):
    return {"claim": "...", "quote": quote, "differences": differences, "verdict": verdict}


@pytest.mark.parametrize("c, supported", [
    (claim("supported"), True),
    # "differences" is only the judge's reasoning; the verdict decides
    (claim("supported", "doesn't say 'permanent'"), True),
    (claim("contradicted", "Jungle Temple, not Underworld"), False),
    (claim("not in excerpts", quote=""), False),
    # a quote that isn't in the excerpts can't support anything
    (claim("supported", quote="Kill a Voodoo Demon in the Jungle Temple"), False),
])
def test_score_claims(c, supported):
    verdict = score({"claims": [c], "coverage": "", "answers_question": "yes", "refuses": False}, SOURCES)
    assert verdict["claims"][0]["supported"] is supported
    assert verdict["faithful"] is supported


@pytest.mark.parametrize("answers, refuses, claims, answerable, rating", [
    ("yes", False, [], True, "yes"),
    ("partially", False, [], True, "partially"),
    # a "yes" that gets a detail wrong is only partly right
    ("yes", False, [claim("contradicted", "Jungle Temple, not Underworld")], True, "partially"),
    # out of scope: a refusal is right, whichever way the judge flags it
    ("no", True, [], False, "yes"),
    ("yes", False, [], False, "yes"),
    ("no", False, [], False, "no"),
])
def test_score_rating(answers, refuses, claims, answerable, rating):
    verdict = {"claims": claims, "coverage": "", "answers_question": answers, "refuses": refuses}
    scored = score(verdict, SOURCES, answerable)
    assert scored["rating"] == rating
    assert scored["correct"] is (rating == "yes")


@pytest.mark.parametrize("answer, rating", [
    # a refusal the judge didn't flag still counts for an out-of-scope question
    ("There is no Diamond Excalibur. The sources cover Excalibur [1]. The wiki sources don't cover this.", "yes"),
    ("Craft it from 12 Hallowed Bars [1].", "no"),
])
def test_out_of_scope_refusal_in_answer(answer, rating):
    verdict = {"claims": [], "coverage": "", "answers_question": "no", "refuses": False}
    assert score(verdict, SOURCES, False, answer)["rating"] == rating
    # answerable questions ignore the pattern: "no" stays "no"
    verdict = {"claims": [], "coverage": "", "answers_question": "no", "refuses": False}
    assert score(verdict, SOURCES, True, answer)["rating"] == "no"


from terraria_rag.judge import cohen_kappa  # noqa: E402


@pytest.mark.parametrize("a, b, kappa", [
    ([True, False, True, False], [True, False, True, False], 1.0),     # perfect
    ([True, True, False, False], [True, False, True, False], 0.0),     # chance level
    # 80% raw agreement, but the judge just says True for everything: kappa 0
    ([True, True, True, True, False], [True, True, True, True, True], 0.0),
    (["yes", "partially", "no", "yes"], ["yes", "partially", "yes", "yes"], 5 / 9),  # (0.75 - 0.4375) / 0.5625
])
def test_cohen_kappa(a, b, kappa):
    assert cohen_kappa(a, b) == pytest.approx(kappa)


def test_cohen_kappa_undefined():
    assert cohen_kappa([True, True], [True, True]) is None


class FakeClient:
    """Replies with the given finish reasons in turn, and records each request."""
    def __init__(self, finishes):
        self.finishes, self.requests = list(finishes), []
        self.chat = self.completions = self

    def create(self, **request):
        self.requests.append(request)
        verdict = {"claims": [], "coverage": "", "answers_question": "yes", "refuses": False}
        message = SimpleNamespace(content=json.dumps(verdict))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self.finishes.pop(0), message=message)])


@pytest.mark.parametrize("finishes, calls, retried, error", [
    (["stop"], 1, False, None),
    (["length", "stop"], 2, True, None),  # a looping verdict is retried once
    (["length", "length"], 2, None, "verdict cut off at 4096 tokens"),
])
def test_judge_one_retries_a_cut_off_verdict(finishes, calls, retried, error):
    client = FakeClient(finishes)
    verdict = judge_one(client, "m", {"question": "q", "answer": []}, {"answer": "a"}, [], think=False)
    assert len(client.requests) == calls
    assert verdict.get("retried") == retried and verdict.get("error") == error
    if calls == 2:
        assert "temperature" not in client.requests[0] and client.requests[1]["temperature"] == RETRY_TEMPERATURE


def test_quote_in_reads_a_literal_backslash_n_as_a_line_break():
    # from the 133-question run: the judge wrote the line breaks as "\\n"
    bosses = ["The Twins", "The Destroyer", "Skeletron Prime", "Plantera", "Golem"]
    fact = ("Queen Slime > progression\nQueen Slime (Hardmode, optional).\nAfter the first kill (Aftermath):\n"
            "- If King Slime has already been defeated, the Princess will begin selling Royal Romance.\n"
            "- The Queen Slime emote is unlocked.\nNext on the wiki's boss list, in order:\n"
            + "\n".join(f"- {b} (Hardmode, on the main path)" for b in bosses))
    quote = "Next on the wiki's boss list, in order:" + "".join(f"\\n- {b} (Hardmode, on the main path)" for b in bosses)
    assert quote_in(quote, [{"text": fact}])


def test_load_questions_uses_the_runs_file(tmp_path):
    from terraria_rag.judge import load_questions
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "only-here", "question": "?"}\n\n', encoding="utf-8")
    assert set(load_questions({"questions": str(path)})) == {"only-here"}
    assert "only-here" not in load_questions({})  # older runs: the default file
