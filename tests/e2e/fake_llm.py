"""A deterministic OpenAI-compatible model server for the end-to-end tests (DEVLOG §109).

Only the model is fake: the API, the search index, the agent loop and the web
app are the real ones. The fake answers the four kinds of call the app makes
the way a model would, from what is in the request:

- planner (a request with tools): one `search` call on the first turn, then DONE
- filter / sufficiency (short non-streamed calls): keep every excerpt / SUFFICIENT
- follow-ups (the follow-up system prompt): two suggested questions, one per line
- answer (streamed): some reasoning, then an answer that cites excerpt [1] by
  its page, word by word, with usage in the last chunk

Markers in the question script failures and timing, like fixtures:
  "e2e:slow"    the answer streams slowly (to test Stop)
  "e2e:empty"   reasoning runs to the output cap with no answer (the fallback
                then asks again without reasoning, which answers)
  "e2e:outage"  every chat call fails with HTTP 500

GET /_requests returns the chat requests received (bodies), for assertions.
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "fake-model"
PRICE = {"prompt": "0.0000002", "completion": "0.000001"}  # USD per token, like OVH's list


class FakeLLM:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()

    def chat_requests(self):
        with self.lock:
            return list(self.requests)

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "pricing": PRICE}]})
                if self.path == "/_requests":
                    return self._json(200, fake.chat_requests())
                self._json(404, {"message": "not found"})  # e.g. Ollama's /api/version: this isn't Ollama

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return self._json(404, {"message": "not found"})
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.requests.append(body)
                text = "\n".join(m.get("content") or "" for m in body["messages"])
                if "e2e:outage" in text:
                    return self._json(500, {"message": "upstream exploded"})
                if body.get("tools"):
                    return self._json(200, _completion(**_plan(body["messages"])))
                if "suggest follow-up questions" in text:
                    reply = "Where do I find a Lens?\nWhat drops the Suspicious Looking Eye?\n"
                    return self._json(200, _completion(content=reply))
                if not body.get("stream"):
                    reply = "SUFFICIENT" if "INSUFFICIENT" in text else "1, 2, 3"  # sufficiency / filter
                    return self._json(200, _completion(content=reply))
                self._stream(body, text)

            def _stream(self, body, text):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                thinking = body.get("reasoning_effort") != "none"
                delay = 0.25 if "e2e:slow" in text else 0.0
                if thinking and "e2e:empty" in text:
                    pieces, finish = [("reasoning", "thinking and thinking ")] * 20, "length"
                else:
                    reasoning = [("reasoning", "Let me check the excerpts. ")] if thinking else []
                    pieces = reasoning + [("content", w + " ") for w in _answer(text).split(" ")]
                    finish = "stop"
                try:
                    for n, (kind, piece) in enumerate(pieces):
                        last = n == len(pieces) - 1
                        delta = {"reasoning_content": piece} if kind == "reasoning" else {"content": piece}
                        self._event({"choices": [{"index": 0, "delta": delta, "finish_reason": finish if last else None}]})
                        time.sleep(delay)
                    if (body.get("stream_options") or {}).get("include_usage"):
                        self._event({"choices": [], "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": len(pieces),
                                                              "completion_tokens_details": {"reasoning_tokens": 0}}})
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the API closed the stream (Stop in the browser): fine

            def _event(self, chunk):
                chunk = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": MODEL, **chunk}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()

        return Handler


def _plan(messages):
    """First turn: search one page; once a tool result is in: DONE."""
    if any(m.get("role") == "tool" for m in messages):
        return {"content": "DONE"}
    return {"tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "search", "arguments": json.dumps({"query": "Suspicious Looking Eye"})}}]}


def _answer(text):
    """An answer citing excerpt [1] by its page name (taken from its URL)."""
    m = re.search(r"\[1\][^\n]*?/wiki/([^\s]+)", text)
    page = m.group(1).replace("_", " ") if m else "the wiki"
    return f"The {page} page explains it: use the item at night to start the fight [1]."


def _completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"id": "chatcmpl-fake", "object": "chat.completion", "model": MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 0}}}
