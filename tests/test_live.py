"""Against real llama-server and GPU. Run with: uv run pytest -m live

Needs qwen3-embedding:0.6b in the default store (``sallm-server pull
qwen3-embedding:0.6b``).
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
# Ollama's vector for "hello world" (first values), recorded 2026-12-12.
OLLAMA_HELLO = [-0.015657715, 0.017408758, -0.011829868]


@pytest.fixture(scope="module")
def client():
    settings = load_settings()
    try:
        Store(settings.models_dir).get(MODEL)
    except ModelNotFound:
        pytest.skip(f"{MODEL} not pulled")
    with TestClient(create_app(settings)) as c:
        yield c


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
