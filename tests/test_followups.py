from types import SimpleNamespace

from terraria_rag import followups

RESULTS = [
    {"title": "Terra Blade", "sections": ["Terra Blade", "Terra Blade > Crafting"]},
    {"title": "True Excalibur", "sections": ["True Excalibur"]},
]
ANSWER = "Craft it from a True Night's Edge [1] and a True Excalibur [2] at a Mythril Anvil."


def fake_client(content=None, finish="stop", error=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


def test_clean_keeps_short_distinct_questions():
    got = followups.clean(["1. Where do I find the Broken Hero Sword?",
                           "where do i find the broken hero sword?",          # duplicate
                           "How do I craft the Terra Blade?",                 # the question itself
                           "Here are some questions:",                        # not a question
                           "- What does the Terra Blade lead to?",
                           "questions?", ']}```json5{?',                      # junk seen from OVH's model
                           "Why " + "very " * 30 + "long?",                   # too long
                           "",
                           "Which anvil do I need for True Excalibur?",
                           "One more question than allowed?"],
                          "How do I craft the Terra Blade?")
    assert got == ["Where do I find the Broken Hero Sword?", "What does the Terra Blade lead to?",
                   "Which anvil do I need for True Excalibur?"]
    # a lowercase, unpunctuated style (copied from the user's question) still counts
    assert followups.clean(["where to find lenses for the eye", "lenses are found on demon eyes",
                            "how to beat the second phase."], "how do i sumon the eye") == [
        "Where to find lenses for the eye?", "How to beat the second phase?"]


def test_suggest_asks_without_reasoning_and_returns_cleaned_lines(monkeypatch):
    monkeypatch.setattr(followups, "request_options", lambda think, **kw: {"think": think, **kw})
    client, calls = fake_client("Where do I find the Broken Hero Sword?\nWhat does Mothron drop?\n")
    got = followups.suggest(client, "m", "How do I craft the Terra Blade?", ANSWER, RESULTS)
    assert got == ["Where do I find the Broken Hero Sword?", "What does Mothron drop?"]
    call = calls[0]
    assert call["think"] is False and call["temperature"] == 0 and call["model"] == "m"
    assert "response_format" not in call and call["timeout"] == followups.TIMEOUT_S
    user = call["messages"][1]["content"]
    assert "[1]" not in user and "- Terra Blade > Crafting" in user and "- True Excalibur" in user


def test_suggest_gives_nothing_on_problems(monkeypatch):
    monkeypatch.setattr(followups, "request_options", lambda think, **kw: {})
    args = ("How do I craft the Terra Blade?", ANSWER, RESULTS)
    assert followups.suggest(fake_client("Sure! Here you go.")[0], "m", *args) == []
    # cut off: complete lines are kept, the last (maybe half) line is dropped
    cut = fake_client("What does Mothron drop?\nWhere do I find a Solar Tab?", finish="length")[0]
    assert followups.suggest(cut, "m", *args) == ["What does Mothron drop?"]
    assert followups.suggest(fake_client(error=TimeoutError("slow"))[0], "m", *args) == []
    client, calls = fake_client("{}")
    assert followups.suggest(client, "m", "q?", "", RESULTS) == [] and calls == []  # no answer: no call


def test_craft_questions_about_uncraftable_things_ask_how_to_get_them():
    recipes = {"Terra Blade": [{"station": "Mythril Anvil"}], "Bloody Tear": [{"station": "Shimmer"}],
               "Fossil Helmet": [{"station": "Iron Anvil"}]}
    crafted = followups.crafted_names(recipes)
    assert crafted == {"terra blade", "fossil helmet"}  # a Shimmer transmutation isn't crafting
    fix = lambda q: followups.fix_craft(q, crafted)  # noqa: E731
    assert fix("How do I craft the Terra Blade?") == "How do I craft the Terra Blade?"
    crafted_quote = followups.crafted_names({"True Night's Edge": [{"station": "Mythril Anvil"}]})
    assert followups.fix_craft("How do I craft True Night\u2019s Edge?", crafted_quote) == "How do I craft True Night\u2019s Edge?"
    assert fix("How do I craft a Bloody Tear?") == "How do I get a Bloody Tear?"
    assert fix("How to craft Picksaw?") == "How to get Picksaw?"
    assert fix("How do I craft Fossil armor?") == "How do I craft Fossil armor?"  # a set: left alone
    assert fix("How do I craft the Pwnhammer into a better hammer?") == "How do I craft the Pwnhammer into a better hammer?"
    assert fix("Where do I find a Bloody Tear?") == "Where do I find a Bloody Tear?"


def test_suggest_rewrites_and_dedupes_craft_questions(monkeypatch):
    monkeypatch.setattr(followups, "request_options", lambda think, **kw: {})
    client, _ = fake_client("How do I craft a Bloody Tear?\nHow do I get a Bloody Tear?\nWhat does Mothron drop?")
    got = followups.suggest(client, "m", "q?", ANSWER, RESULTS, crafted={"terra blade"})
    assert got == ["How do I get a Bloody Tear?", "What does Mothron drop?"]
