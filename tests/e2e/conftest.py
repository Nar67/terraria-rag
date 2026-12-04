"""Fixtures for the backend end-to-end tests (DEVLOG §109): a demo index built
from samples/, the fake model server (fake_llm.py), and the real API in a
subprocess (uvicorn) talking to both over HTTP.

Run: uv run pytest -m e2e      (not part of the default `uv run pytest`)
The session builds the demo index first (~1 min); nothing touches data/.
"""
import gzip
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from fake_llm import FakeLLM

ROOT = Path(__file__).resolve().parents[2]


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests/e2e/" in str(item.fspath).replace(os.sep, "/") and "live" not in item.keywords:
            item.add_marker(pytest.mark.e2e)


def _run(module, *args, env):
    subprocess.run([sys.executable, "-m", f"terraria_rag.{module}", *args], cwd=ROOT, env=env, check=True,
                   capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="session")
def demo_data(tmp_path_factory):
    """data/ for the 8 sample pages: html → text → chunks → index + facts,
    with the same commands as the demo seed (scripts/seed_demo.sh)."""
    data = tmp_path_factory.mktemp("data")
    (data / "html").mkdir()
    for page in (ROOT / "samples").glob("*.html"):
        (data / "html" / f"{page.name}.gz").write_bytes(gzip.compress(page.read_bytes()))
    env = {**os.environ, "RAG_DATA_DIR": str(data)}
    env.pop("RAG_SEARCH_INDEX", None)
    _run("download", "--from-html", env=env)
    _run("chunk", env=env)
    _run("index", env=env)
    _run("facts", env=env)
    return data


@pytest.fixture(scope="session")
def fake_llm():
    llm = FakeLLM().start()
    yield llm
    llm.stop()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiServer:
    def __init__(self, url, logs, process):
        self.url, self.logs, self.process = url, logs, process

    def log(self, stream):
        """The JSON-lines events of one log stream so far."""
        path = self.logs / f"{stream}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as r:
            return r.status, r.headers, r.read()  # case-insensitive headers

    def post(self, path, body, headers=None):
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.status, r.headers, r.read()  # case-insensitive headers
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()


def _start_api(demo_data, fake_llm, logs, **env_overrides):
    port = _free_port()
    env = {**os.environ, "RAG_DATA_DIR": str(demo_data), "RAG_LLM_URL": fake_llm.url, "RAG_LLM_MODEL": "fake-model",
           "RAG_LLM_STRICT": "1", "RAG_LLM_KEY": "none", "RAG_PUBLIC": "1", "RAG_LOG_DIR": str(logs),
           "RAG_ASK_LIMIT": "1000/3600", "RAG_SEARCH_LIMIT": "1000/3600", "RAG_API_MAX_PARALLEL": "2",
           **env_overrides}
    env.pop("RAG_SEARCH_INDEX", None)
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "terraria_rag.api:app", "--host", "127.0.0.1",
                                "--port", str(port)], cwd=ROOT, env=env,
                               stdout=subprocess.DEVNULL, stderr=open(logs.parent / f"api-{port}.log", "w"))
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"the API exited ({process.returncode}); see {logs.parent}/api-{port}.log")
        try:
            urllib.request.urlopen(url + "/v1/health", timeout=2)
            return ApiServer(url, logs, process)
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise RuntimeError("the API didn't start within 60 s")


@pytest.fixture(scope="session")
def api(demo_data, fake_llm, tmp_path_factory):
    """The real API (public mode, structured logs on) on the demo index and the fake model."""
    logs = tmp_path_factory.mktemp("run") / "logs"
    server = _start_api(demo_data, fake_llm, logs)
    yield server
    server.process.terminate()
    server.process.wait(10)


@pytest.fixture
def start_api(demo_data, fake_llm, tmp_path):
    """Start another API with different settings (e.g. tight limits)."""
    servers = []

    def start(**env):
        servers.append(_start_api(demo_data, fake_llm, tmp_path / "logs", **env))
        return servers[-1]
    yield start
    for s in servers:
        s.process.terminate()
        s.process.wait(10)
