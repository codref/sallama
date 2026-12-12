"""Against real llama-server and GPU. Run with: uv run pytest -m live

Needs qwen3-embedding:0.6b and qwen3.5:0.8b in the default store
(``sallm-server pull <name>``); tests for a missing model are skipped.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from sallm_server.api import create_app
from sallm_server.config import load_settings
from sallm_server.store import ModelNotFound, Store

pytestmark = pytest.mark.live

MODEL = "qwen3-embedding:0.6b"
CHAT = "qwen3.5:0.8b"
# Ollama's vector for "hello world" (first values), recorded 2026-12-12.
OLLAMA_HELLO = [-0.015657715, 0.017408758, -0.011829868]


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(load_settings())) as c:
        yield c


@pytest.fixture(autouse=True)
def _needs(request):
    store = Store(load_settings().models_dir)
    for name in (MODEL, CHAT) if "chat" in request.node.name else (MODEL,):
        try:
            store.get(name)
        except ModelNotFound:
            pytest.skip(f"{name} not pulled")


def test_embedding_matches_ollama(client):
    r = client.post("/api/embed", json={"model": MODEL, "input": ["hello world", "ciao mondo"]})
    assert r.status_code == 200, r.text
    vecs = r.json()["embeddings"]
    assert [len(v) for v in vecs] == [1024, 1024]
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-4) for v in vecs)
    assert vecs[0][:3] == pytest.approx(OLLAMA_HELLO, abs=1e-6)


def test_long_input_is_truncated(client):
    long = "parola " * 20000
    r = client.post("/api/embed", json={"model": MODEL, "input": long})
    assert r.status_code == 200, r.text
    assert r.json()["prompt_eval_count"] <= 8192
    r = client.post("/api/embed", json={"model": MODEL, "input": long, "truncate": False})
    assert r.status_code == 400


def test_chat_answers_and_reuses_cache(client):
    msgs = [{"role": "system", "content": "You answer in one word. " * 40},
            {"role": "user", "content": "Capital of Italy?"}]
    body = {"model": CHAT, "stream": False, "think": False, "messages": msgs, "options": {"temperature": 0}}
    first = client.post("/api/chat", json=body).json()
    assert "rom" in first["message"]["content"].lower()
    second = client.post("/api/chat", json=body).json()
    assert second["prompt_cache_count"] >= second["prompt_eval_count"] - 8


def test_chat_tool_call(client):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = client.post("/api/chat", json={
        "model": CHAT, "stream": False, "think": False, "tools": tools, "options": {"temperature": 0},
        "messages": [{"role": "user", "content": "What is the weather in Turin? Use the tool."}],
    }).json()
    call = r["message"]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather" and "turin" in call["arguments"]["city"].lower()


def test_chat_stream_lines(client):
    r = client.post("/api/chat", json={"model": CHAT, "think": False,
                                       "messages": [{"role": "user", "content": "Count from 1 to 5."}]})
    lines = [line for line in r.text.splitlines() if line]
    assert len(lines) > 3 and '"done": true' in lines[-1]
