"""The model server: settings, client, errors, and streaming one answer.

Any OpenAI-compatible chat server works for answers:
- RAG_LLM_URL    server address (default http://localhost:11434/v1, Ollama)
- RAG_LLM_MODEL  model name; set it empty to use the first model the server
                 lists. Default: qwen3.5-9b-rag-think when the model reasons
                 and qwen3.5-9b-rag without reasoning (models/Modelfile*)
- RAG_LLM_KEY    API key, if the server needs one
- RAG_LLM_TIMEOUT  seconds to wait for the server (default 300)
- RAG_LLM_STRICT  1 = the server takes only standard OpenAI request fields
                 (OVH AI Endpoints: 400 on chat_template_kwargs and top_k)
- RAG_LLM_NO_THINK_EFFORT  with RAG_LLM_STRICT: reasoning_effort for "no
                 thinking" (default none; gpt-oss needs low)

The reasoning budget (stop a reasoning model that loops, then make it
answer, DEVLOG §26) continues the turn through Ollama's raw /api/generate in
Qwen's chat format, so it only works with Ollama; on other servers it is off
and the output cap alone limits reasoning (§68).

Used by ask.py, api.py, eval.py, judge.py, citecheck.py and agent.py.
"""
import functools
import json
import logging
import os
import sys
import time
from typing import Any

import openai
from openai import OpenAI

from . import obs

log = logging.getLogger("rag.llm")

LLM_URL = os.environ.get("RAG_LLM_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("RAG_LLM_MODEL")  # unset: by reasoning mode, below; "": ask the server
# Reasoning needs sampling: at temperature 0 Qwen3.5's reasoning looped until
# the cap on up to a third of the questions (DEVLOG §25). Without reasoning,
# temperature 0 keeps answers deterministic.
ANSWER_MODEL = "qwen3.5-9b-rag"        # models/Modelfile: temperature 0
THINK_MODEL = "qwen3.5-9b-rag-think"   # models/Modelfile.think: Qwen's thinking-mode sampling
LLM_KEY = os.environ.get("RAG_LLM_KEY", "none")
LLM_TIMEOUT = float(os.environ.get("RAG_LLM_TIMEOUT", "300"))  # seconds; local models can be slow
LLM_STRICT = os.environ.get("RAG_LLM_STRICT", "") not in ("", "0")
# reasoning_effort for "no thinking" on strict servers: gpt-oss can't switch
# reasoning off (400 on "none"), its lowest is "low" (DEVLOG §101)
NO_THINK_EFFORT = os.environ.get("RAG_LLM_NO_THINK_EFFORT", "none")
# The sampling in models/Modelfile and Modelfile.think. Ollama applies it by
# model name; other servers have one model and their own defaults, so it is
# sent with each request there (top_k/min_p only where the server takes them).
SAMPLING = {
    False: {"temperature": 0, "top_p": 0.95},                            # Modelfile
    True: {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.5},  # Modelfile.think
}
SAMPLING_EXTRA = {False: {"top_k": 20}, True: {"top_k": 20, "min_p": 0}}


def explain(error):
    """A one-line message for errors from the model server."""
    if isinstance(error, openai.APITimeoutError):
        return f"the model at {LLM_URL} did not answer within {LLM_TIMEOUT:.0f} s (RAG_LLM_TIMEOUT)"
    if isinstance(error, openai.APIConnectionError):
        return f"cannot reach the model at {LLM_URL}; is the server running?"
    if isinstance(error, openai.NotFoundError):
        return ("the server doesn't have the model; check RAG_LLM_MODEL, or create it from models/ "
                "(see the Modelfile headers)") if LLM_MODEL != "" else \
            f"not found at {LLM_URL}; is it an OpenAI-compatible /v1 address?"
    if isinstance(error, openai.AuthenticationError):
        return "the server rejected the API key; set RAG_LLM_KEY"
    if isinstance(error, openai.BadRequestError):  # e.g. the prompt is longer than the model's context
        return f"the server rejected the request: {error.message} (try a smaller -k)"
    if isinstance(error, openai.APIStatusError):
        return f"the model server returned an error {error.status_code}: {error.message}"
    return None


def model_for(think):
    """The model to use: RAG_LLM_MODEL if set, else by reasoning mode
    (think=None means the server default, which reasons for Qwen3.5)."""
    if LLM_MODEL is not None:
        return LLM_MODEL
    return ANSWER_MODEL if think is False else THINK_MODEL


def pick_model(client, think=None):
    if model_for(think):
        return model_for(think)
    models = client.models.list().data
    if not models:
        sys.exit(f"the server at {LLM_URL} lists no models; set RAG_LLM_MODEL")
    return models[0].id


def make_client():
    """The OpenAI-compatible client for the model server (one retry). Every
    chat call through it is metered into the usage stream (obs.py)."""
    client = OpenAI(base_url=LLM_URL, api_key=LLM_KEY, timeout=LLM_TIMEOUT, max_retries=1)
    meter(client)
    return client


def _fetch_models():
    import httpx
    reply = httpx.get(f"{LLM_URL.rstrip('/')}/models", headers={"Authorization": f"Bearer {LLM_KEY}"}, timeout=10)
    reply.raise_for_status()
    return reply.json().get("data", [])


def _record_call(kind, model, usage, finish, seconds, complete=True):
    """One usage event (OpenTelemetry GenAI attribute names where they exist).
    Always emitted: /metrics counts it even when no log files are written."""
    tokens_in = getattr(usage, "prompt_tokens", None)
    tokens_out = getattr(usage, "completion_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    obs.emit("usage", "llm_call", **{
        "gen_ai.operation.name": "chat", "gen_ai.request.model": model,
        "server.address": LLM_URL.split("//")[-1].split("/")[0],
        "rag.call_kind": kind, "gen_ai.usage.input_tokens": tokens_in, "gen_ai.usage.output_tokens": tokens_out,
        "rag.usage.reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "gen_ai.response.finish_reasons": finish, "duration_s": round(seconds, 3), "complete": complete,
        "cost_usd": obs.cost(model, tokens_in, tokens_out, obs.prices(_fetch_models))})


class _MeteredStream:
    """A streamed reply that records its usage once, when it ends or is closed
    (closed early = no usage from the server: tokens null, complete false)."""

    def __init__(self, stream, record):
        self.stream, self.record = stream, record
        self.usage, self.finish, self.done = None, [], False

    def __iter__(self):
        try:
            for event in self.stream:
                if getattr(event, "usage", None) is not None:
                    self.usage = event.usage
                for choice in getattr(event, "choices", None) or []:
                    if choice.finish_reason:
                        self.finish.append(choice.finish_reason)
                yield event
        finally:
            self._finish(complete=self.usage is not None)

    def close(self):
        self.stream.close()
        self._finish(complete=False)

    def _finish(self, complete):
        if not self.done:
            self.done = True
            self.record(self.usage, self.finish, complete)


def meter(client):
    """Wrap client.chat.completions.create so every call is recorded in the
    usage stream. Streamed calls ask for usage in their last event."""
    completions = client.chat.completions
    create = completions.create

    def metered(*args, **kwargs):
        kind = obs.call_kind.get() or ("planner" if kwargs.get("tools") else
                                       "answer" if kwargs.get("stream") else "plain")
        model, started = kwargs.get("model"), time.monotonic()
        if kwargs.get("stream"):
            kwargs.setdefault("stream_options", {"include_usage": True})
            return _MeteredStream(create(*args, **kwargs), lambda usage, finish, complete: _record_call(
                kind, model, usage, finish, time.monotonic() - started, complete))
        reply = create(*args, **kwargs)
        _record_call(kind, model, reply.usage, [c.finish_reason for c in reply.choices], time.monotonic() - started)
        return reply
    completions.create = metered
    return client


def server_base():
    return LLM_URL.rstrip("/").removesuffix("/v1")


@functools.cache
def _probe_ollama(base):
    import httpx
    reply = httpx.get(f"{base}/api/version", timeout=5)
    return reply.status_code == 200 and "version" in reply.text


def server_is_ollama():
    """Whether the model server is Ollama (it answers /api/version). An
    unreachable server counts as Ollama, the default: the answer request will
    report the real problem. Checked once per address."""
    import httpx
    try:
        return _probe_ollama(server_base())
    except httpx.HTTPError:
        return True


class ThinkFilter:
    """Split streamed text into reasoning (inside <think>...</think>) and answer.

    Streamed pieces can end in the middle of a tag ("...</th" + "ink>..."),
    so up to a tag's length of text is held back until it can be decided.
    """
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, on_reasoning, on_answer):
        self.on_reasoning, self.on_answer = on_reasoning, on_answer
        self.buf, self.inside = "", False

    def feed(self, text):
        self.buf += text
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            emit = self.on_reasoning if self.inside else self.on_answer
            i = self.buf.find(tag)
            if i >= 0:
                emit(self.buf[:i])
                self.buf, self.inside = self.buf[i + len(tag):], not self.inside
                continue
            # Keep a tail that could be the start of the tag; emit the rest.
            keep = next((n for n in range(min(len(tag) - 1, len(self.buf)), 0, -1)
                         if tag.startswith(self.buf[-n:])), 0)
            emit(self.buf[:len(self.buf) - keep])
            self.buf = self.buf[len(self.buf) - keep:]
            return

    def flush(self):
        (self.on_reasoning if self.inside else self.on_answer)(self.buf)
        self.buf = ""


def thinking_options(think):
    """Request fields that switch the model's reasoning on or off.

    Servers disagree on the switch, so both are sent: llama.cpp/vLLM-style
    servers read the Qwen3 chat-template flag, Ollama only honours
    reasoning_effort ("none" turns thinking off; its own think=false and the
    template flag were ignored through /v1 in testing). None sends nothing."""
    if think is None:
        return {}
    options: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": think}}
    if not think:
        options["reasoning_effort"] = "none"
    return options


def request_options(think, temperature=None, seed=None):
    """Keyword arguments for chat.completions.create: the reasoning switch and
    the sampling. think: True/False/None as in thinking_options; temperature
    and seed, when given, override the defaults.

    Ollama: exactly what was sent before (the Modelfile does the sampling).
    Other servers: the Modelfile sampling as request fields; with
    RAG_LLM_STRICT only standard OpenAI fields (reasoning_effort, no
    chat_template_kwargs, top_k or min_p)."""
    explicit = {k: v for k, v in (("temperature", temperature), ("seed", seed)) if v is not None}
    if server_is_ollama():
        return {"extra_body": thinking_options(think) or None, **explicit}
    reasons = think is not False
    options: dict[str, Any] = dict(SAMPLING[reasons])
    if LLM_STRICT:
        if think is False:
            options["reasoning_effort"] = NO_THINK_EFFORT
        extra = {}
    else:
        extra = {**thinking_options(think), **SAMPLING_EXTRA[reasons]}
    return {**options, **explicit, "extra_body": extra or None}


# Output caps. Without them a model stuck in a loop generates until the context
# is full: thinking + forced JSON once ran 19-29k tokens (5-7 min of full GPU
# load) and froze the whole PC (DEVLOG §20). Normal answers are 150-300 tokens;
# with reasoning first they were 2,200-2,600.
MAX_ANSWER_TOKENS = 1024
MAX_THINKING_TOKENS = 4096  # reasoning counts toward the cap


def max_answer_tokens(think):
    """The output cap: tight without reasoning, roomier when the model may reason
    (think=True, or None = server default, which reasons for Qwen3.5)."""
    return MAX_ANSWER_TOKENS if think is False else MAX_THINKING_TOKENS


# Reasoning budget (DEVLOG §26). Ollama has none, and a reasoning model can
# loop until the output cap, leaving no answer (8 of 92 even with the -think
# sampling model). Qwen's own recipe: once the reasoning reaches the budget,
# stop it, append this early-stop sentence and close the think block, and let
# the model write the answer from the reasoning it has. Counted in streamed
# pieces, which are about one token each.
REASONING_BUDGET = 3072
EARLY_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution "
              "based on the thinking directly now.\n</think>\n\n")


def chatml(messages):
    """The messages in Qwen's chat format, as Ollama renders them for Qwen3.5
    (checked: identical output through /api/chat and this text via raw generate)."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


END_THINK = "\n</think>\n\n"


def finish_after_reasoning(model, messages, reasoning, on_answer, temperature=None, seed=None, close=EARLY_STOP):
    """Let the model answer now, after its reasoning was stopped at the budget
    (or ended by itself without an answer: close=END_THINK).

    Uses Ollama's raw /api/generate to continue the assistant turn after the
    early-stop sentence (the /v1 API can't continue a turn). Returns True if
    the answer itself was cut off."""
    import httpx  # installed with openai

    prompt = chatml(messages) + "<|im_start|>assistant\n<think>\n" + reasoning.strip() + close
    options = {"num_predict": MAX_ANSWER_TOKENS}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed
    body = {"model": model, "prompt": prompt, "raw": True, "stream": True, "options": options}
    headers = {"Authorization": f"Bearer {LLM_KEY}"} if LLM_KEY != "none" else {}
    try:
        with httpx.stream("POST", f"{server_base()}/api/generate", json=body, headers=headers,
                          timeout=LLM_TIMEOUT) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if not line:
                    continue
                part = json.loads(line)
                on_answer(part.get("response", ""))
                if part.get("done"):
                    return part.get("done_reason") == "length"
    except httpx.HTTPError as e:  # not Ollama, or it failed: no answer, but say why
        log.warning(f"could not continue after the reasoning budget ({e}); only Ollama is supported")
    return True


def generate(client, model, messages, think, temperature=None, seed=None, max_tokens=None,
             on_reasoning=lambda text: None, on_answer=lambda text: None, budget=None):
    """One answer, streamed through the callbacks; returns
    {"answer", "cut_off", "budget_forced", "retried_without_reasoning"}.

    think: True/False to switch reasoning on/off through the chat template,
    None to send nothing and leave it to the server. Reasoning longer than
    REASONING_BUDGET (or `budget`, for experiments) is stopped and the model
    is made to answer (see above).
    """
    stream = client.chat.completions.create(
        model=model, messages=messages, stream=True,
        max_tokens=max_tokens or max_answer_tokens(think),
        **request_options(think, temperature, seed))  # seed: repeatable runs with a sampling model
    reasoning, answer = [], []
    cut_off = over_budget = False

    def got_reasoning(text):
        if text:
            reasoning.append(text)
            on_reasoning(text)

    def got_answer(text):
        if text:
            answer.append(text)
            on_answer(text)

    # Some servers send reasoning in a separate field, others inline between
    # <think> tags; either way it is kept out of the answer.
    tags = ThinkFilter(got_reasoning, got_answer)
    budget = None if think is False else (budget or REASONING_BUDGET)
    can_continue = server_is_ollama()  # finishing after the reasoning needs Ollama's raw API
    if budget and not can_continue:
        _warn_once("the model server isn't Ollama: no reasoning budget, only the output cap")
        budget = None
    try:
        for event in stream:
            if not event.choices:
                continue
            choice = event.choices[0]
            cut_off = cut_off or choice.finish_reason == "length"
            got_reasoning(getattr(choice.delta, "reasoning_content", None) or getattr(choice.delta, "reasoning", None))
            tags.feed(choice.delta.content or "")
            if budget and not answer and len(reasoning) >= budget:
                over_budget = True
                stream.close()  # stops the generation on the server
                break
    except BaseException:
        # a callback gave up (the API's client went away, §93): closing the
        # connection stops the generation on the server too
        stream.close()
        raise
    tags.flush()
    if over_budget:
        cut_off = finish_after_reasoning(model, messages, "".join(reasoning), got_answer, temperature, seed)
    elif reasoning and not answer and not cut_off and can_continue:
        # Now and then the model ends its turn right after reasoning, with no
        # answer at all (rune-wizard-spawn, §45): let it write the answer.
        log.info("reasoning ended without an answer; asking for the answer")
        cut_off = finish_after_reasoning(model, messages, "".join(reasoning), got_answer, temperature, seed,
                                         close=END_THINK)
    retried = False
    if not "".join(answer).strip() and not can_continue and think is not False:
        # Off Ollama there is no reasoning budget (§68): reasoning that runs
        # to the output cap, or ends without an answer, leaves nothing
        # (ftw-seed on OVH, §105). Ask once more without reasoning.
        log.info("no answer after reasoning; asking again without reasoning")
        retried = True
        kind = obs.call_kind.set("retry")
        try:
            cut_off = generate(client, model, messages, False, seed=seed, max_tokens=None,
                               on_answer=got_answer)["cut_off"]
        finally:
            obs.call_kind.reset(kind)
    return {"answer": "".join(answer).strip(), "cut_off": cut_off, "budget_forced": over_budget,
            "retried_without_reasoning": retried}


@functools.cache
def _warn_once(message):
    log.warning(message)
