"""Agent experiment options (§73): search cap, stop on nothing new, replace,
filter, sufficiency check."""
import json
from types import SimpleNamespace

from terraria_rag import agent
from test_agent import FakeSearcher, tool_call

S = agent.SEARCH_K


def research_nofilter(*args, **kwargs):
    """agent.research without the default filter (§75): tests of the search loop itself."""
    return agent.research(*args, filter_found=False, **kwargs)


def client(turns, text=()):
    """turns: per planning turn (a call with tools), the queries it calls;
    text: replies to the calls without tools (sufficiency check, filter)."""
    turns, text = iter(turns), iter(text)

    def create(**kwargs):
        if "tools" not in kwargs:
            message = SimpleNamespace(content=next(text), tool_calls=None)
        else:
            queries = next(turns, [])
            message = SimpleNamespace(content="" if queries else "DONE",
                                      tool_calls=[tool_call(q, n) for n, q in enumerate(queries)] or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def queries(trace):
    return [t["query"] for t in trace]


def test_loop_without_options():
    _, trace = research_nofilter("Q", FakeSearcher(), client([["A", "B"], ["C"], []]), "m", k=8)
    assert queries(trace) == ["Q", "A", "B", "C"]


def test_max_searches_caps_calls():
    _, trace = research_nofilter("Q", FakeSearcher(), client([["A", "B", "C"], ["D"], []]), "m", k=8, max_searches=2)
    assert queries(trace) == ["Q", "A", "B"]


def test_stop_on_nothing_new():
    class Same(FakeSearcher):  # every search returns the first search's chunks: nothing new
        def search(self, query, k=8, **kw):
            return super().search("Q", k=k)
    _, trace = research_nofilter("Q", Same(), client([["A"], ["B"], []]), "m", k=8, stop_on_nothing_new=True)
    assert queries(trace) == ["Q", "A"]


def test_replace_keeps_k_wiki_chunks():
    results, _ = research_nofilter("Q", FakeSearcher(), client([["A"], []]), "m", k=8, replace=True)
    assert len(results) == 8
    assert [r["id"] for r in results][-S:] == [f"a#{i}" for i in range(S)]   # agent results kept
    assert "q#7" not in {r["id"] for r in results}                          # lowest-ranked first chunk gone


def test_filter_found_keeps_picked():
    results, _ = agent.research("Q", FakeSearcher(), client([["A"], []], text=["2"]), "m", k=8, filter_found=True)
    assert [r["id"] for r in results][8:] == ["a#1"]


def test_sufficiency_skips_search():
    results, trace = research_nofilter("Q", FakeSearcher(), client([["A"], []], text=["SUFFICIENT"]), "m", k=8,
                                    sufficiency=True)
    assert queries(trace) == ["Q"] and len(results) == 8 and trace[0]["check"] == "SUFFICIENT"


def test_sufficiency_insufficient_searches():
    _, trace = research_nofilter("Q", FakeSearcher(), client([["A"], []], text=["INSUFFICIENT: the seller"]), "m",
                              k=8, sufficiency=True)
    assert queries(trace) == ["Q", "A"]


def test_parse_agent_options():
    from terraria_rag.eval import parse_agent_options
    assert parse_agent_options("max_searches=2, replace") == {"max_searches": 2, "replace": True}


def test_prompt_option_selects_the_planning_prompt():
    seen = {}

    def create(**kwargs):
        seen["system"] = kwargs["messages"][0]["content"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="DONE", tool_calls=None))])
    c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent.research("Q", FakeSearcher(), c, "m", k=8)  # the default since §75
    assert seen["system"] == agent.AGENT_PROMPT_V1
    agent.research("Q", FakeSearcher(), c, "m", k=8, prompt="v2")
    assert seen["system"] == agent.AGENT_PROMPT
    agent.research("Q", FakeSearcher(), c, "m", k=8, prompt="v3")
    assert seen["system"] == agent.AGENT_PROMPT_V1 + agent.PROGRESSION_HINT
    agent.research("Q", FakeSearcher(), c, "m", k=8, prompt="v4")
    assert seen["system"] == agent.AGENT_PROMPT_V1 + agent.PROGRESSION_HINT_ONE


def test_parse_prompt_option():
    from terraria_rag.eval import parse_agent_options
    assert parse_agent_options("prompt=v1,max_searches=2") == {"prompt": "v1", "max_searches": 2}



class TwoPages(FakeSearcher):
    """The first search as usual; an agent search returns one chunk of the named
    page ("Blade of Grass") and one of another page."""
    def search(self, query, k=8, **kw):
        if query == "Q":
            return super().search(query, k=k)
        return [{"id": "bog#0", "title": "Blade of Grass", "sections": ["Blade of Grass"], "kind": "content",
                 "url": "u", "text": "recipe"},
                {"id": "other#0", "title": "Stinger", "sections": ["Stinger"], "kind": "content",
                 "url": "u", "text": "drops"}]


def test_keep_named_keeps_the_named_page_without_asking():
    results, _ = agent.research("Q", TwoPages(), client([["Blade of Grass drop source"], []], text=["NONE"]), "m",
                                k=8, filter_found=True, keep_named=True)
    assert [r["id"] for r in results][8:] == ["bog#0"]  # named page kept, the other filtered out


def test_filter_without_keep_named_drops_both():
    results, _ = agent.research("Q", TwoPages(), client([["Blade of Grass drop source"], []], text=["NONE"]), "m",
                                k=8, filter_found=True)
    assert [r["id"] for r in results][8:] == []


def test_named():
    assert agent._named("Blade of Grass", "Blade of Grass drop source")
    assert agent._named("Light's Bane", "light's bane drop")
    assert not agent._named("Grass", "Blade of Grassy hills")


def test_defaults_are_the_first_prompt_with_the_filter():
    assert agent.AGENT_DEFAULTS == {"prompt": "v1", "filter_found": True, "max_searches": 10}
    from terraria_rag.eval import parse_agent_options
    assert parse_agent_options("filter_found=false,prompt=v2") == {"filter_found": False, "prompt": "v2"}



def test_default_cap_stops_a_runaway():
    """One turn asking for 15 lookups: only the first 10 run (§81)."""
    _, trace = research_nofilter("Q", FakeSearcher(), client([[f"T{i}" for i in range(15)], []]), "m", k=1)
    assert len(trace) == 1 + 10



def test_planner_think_switches_reasoning_on_for_planning_turns():
    seen = []

    def create(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="DONE", tool_calls=None))])
    c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    research_nofilter("Q", FakeSearcher(), c, "m", k=8, planner_think=True)
    assert seen[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert seen[0]["max_tokens"] == agent.THINK_STEP_TOKENS
    research_nofilter("Q", FakeSearcher(), c, "m", k=8)
    assert "reasoning_effort" in seen[1]["extra_body"]  # off by default
