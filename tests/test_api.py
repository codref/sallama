from __future__ import annotations

import math
import time

import pytest
from fastapi.testclient import TestClient

from sallm_server.api import create_app
from sallm_server.config import ModelSettings, Settings
from sallm_server.engine import InputTooLong, ModelSpec, build_argv
from sallm_server.manager import ModelManager, parse_keep_alive

from helpers import add_model, model_store


class FakeEngine:
    """Stands in for llama-server: vectors encode the input length."""

    instances: list["FakeEngine"] = []

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.alive = False
        self.pid = None
        self.loaded_at = 0.0
        self.load_seconds = 0.0
        self.calls: list[list] = []
        FakeEngine.instances.append(self)

    async def start(self):
        self.alive, self.loaded_at, self.load_seconds = True, time.time(), 0.5

    async def stop(self):
        self.alive = False

    async def tokenize(self, text):
        return list(range(len(text.split())))

    async def embed(self, inputs):
        self.calls.append(list(inputs))
        limit = self.spec.ctx_per_slot
        if any(isinstance(x, str) and len(x.split()) > limit for x in inputs):
            raise InputTooLong("input is too large to process")
        vecs = []
        for x in inputs:
            n = float(len(x.split()) if isinstance(x, str) else len(x))
            vecs.append([n, 1.0, 0.0, 0.0])
        return vecs, sum(len(x.split()) if isinstance(x, str) else len(x) for x in inputs)


@pytest.fixture
def client(tmp_path):
    FakeEngine.instances.clear()
    settings = Settings(home=tmp_path)
    settings.embedding_defaults = ModelSettings(device="CUDA1", ctx_size=8, parallel=1)
    store = model_store(tmp_path)
    add_model(store, "qwen3-embedding:0.6b")
    add_model(store, "chat:7b", embedding=False)
    manager = ModelManager(settings, store, engine_factory=FakeEngine)
    with TestClient(create_app(settings, store, manager)) as c:
        yield c


def test_tags_and_show(client):
    tags = client.get("/api/tags").json()["models"]
    assert {m["name"] for m in tags} == {"qwen3-embedding:0.6b", "chat:7b"}
    entry = next(m for m in tags if m["name"] == "qwen3-embedding:0.6b")
    assert entry["details"]["quantization_level"] == "Q8_0"
    assert len(entry["digest"]) == 64

    show = client.post("/api/show", json={"model": "qwen3-embedding:0.6b"}).json()
    assert show["capabilities"] == ["embedding"]
    assert show["model_info"]["qwen3.context_length"] == 32768
    assert "temperature 0.6" in show["parameters"]
    assert client.post("/api/show", json={"name": "chat:7b"}).json()["capabilities"] == ["completion"]


def test_unknown_model_is_404(client):
    r = client.post("/api/embed", json={"model": "missing:1", "input": "x"})
    assert r.status_code == 404
    assert "not found" in r.json()["error"]
    r = client.post("/v1/embeddings", json={"model": "missing:1", "input": "x"})
    assert r.status_code == 404
    assert "not found" in r.json()["error"]["message"]


def test_api_embed(client):
    r = client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": ["a b", "c"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["embeddings"] == [[2.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    assert body["prompt_eval_count"] == 3
    assert body["load_duration"] > 0  # loaded by this request
    again = client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": "x"}).json()
    assert again["load_duration"] == 0
    assert len(FakeEngine.instances) == 1  # stayed loaded


def test_embedding_spec_uses_settings(client):
    client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": "x"})
    spec = FakeEngine.instances[0].spec
    assert (spec.kind, spec.device, spec.ctx_size, spec.parallel) == ("embedding", "CUDA1", 8, 1)


def test_chat_model_refuses_embeddings_without_loading(client):
    r = client.post("/api/embed", json={"model": "chat:7b", "input": "x"})
    assert r.status_code == 400
    assert FakeEngine.instances == []


def test_truncate(client):
    long = " ".join(["w"] * 20)  # 20 tokens, context is 8
    r = client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": long})
    assert r.status_code == 200
    assert FakeEngine.instances[0].calls[-1] == [list(range(6))]  # cut to ctx - 2
    r = client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": long, "truncate": False})
    assert r.status_code == 400
    assert "exceeds the context length" in r.json()["error"]


def test_dimensions_truncate_and_renormalise(client):
    r = client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": "a b", "dimensions": 2})
    vec = r.json()["embeddings"][0]
    assert len(vec) == 2
    assert math.isclose(math.hypot(*vec), 1.0)


def test_legacy_embeddings(client):
    r = client.post("/api/embeddings", json={"model": "qwen3-embedding:0.6b", "prompt": "a b"})
    assert r.json() == {"embedding": [2.0, 1.0, 0.0, 0.0]}


def test_openai_embeddings(client):
    r = client.post("/v1/embeddings", json={"model": "qwen3-embedding:0.6b", "input": ["a", "b c"]})
    body = r.json()
    assert body["object"] == "list"
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert body["usage"]["prompt_tokens"] == 3
    b64 = client.post(
        "/v1/embeddings",
        json={"model": "qwen3-embedding:0.6b", "input": "a", "encoding_format": "base64"},
    ).json()
    assert isinstance(b64["data"][0]["embedding"], str)
    models = client.get("/v1/models").json()["data"]
    assert {m["id"] for m in models} == {"qwen3-embedding:0.6b", "chat:7b"}


def test_ps_and_keep_alive_zero(client):
    client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": "x"})
    running = client.get("/api/ps").json()["models"]
    assert [m["name"] for m in running] == ["qwen3-embedding:0.6b"]
    assert running[0]["context_length"] == 8
    client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": "x", "keep_alive": 0})
    assert client.get("/api/ps").json()["models"] == []


def test_delete(client):
    assert client.request("DELETE", "/api/delete", json={"model": "chat:7b"}).status_code == 200
    assert {m["name"] for m in client.get("/api/tags").json()["models"]} == {"qwen3-embedding:0.6b"}


def test_bad_bodies(client):
    assert client.post("/api/embed", content=b"{nope").status_code == 400
    assert client.post("/api/embed", json={"input": "x"}).status_code == 400
    assert client.post("/api/embed", json={"model": "qwen3-embedding:0.6b", "input": 5}).status_code == 400


@pytest.mark.parametrize(
    "value, expected",
    [(None, 1800), (0, 0), ("0", 0), (-1, -1), ("-1", -1), ("30s", 30), ("5m", 300), ("1h30m", 5400), (90, 90)],
)
def test_parse_keep_alive(value, expected):
    assert parse_keep_alive(value, 1800) == expected


def test_parse_keep_alive_rejects_garbage():
    with pytest.raises(ValueError):
        parse_keep_alive("5 minutes", 1800)


def test_build_argv_embedding(tmp_path):
    spec = ModelSpec(name="e:1", kind="embedding", weights=tmp_path / "w", ctx_size=8192, parallel=2, device="CUDA1")
    argv = build_argv(spec, "llama-server", 1234)
    assert argv[argv.index("--device") + 1] == "CUDA0"  # GPU1 is the only one it sees
    assert "--embeddings" in argv
    assert argv[argv.index("--ubatch-size") + 1] == "4096"  # per slot
    assert argv[argv.index("--port") + 1] == "1234"


def test_device_env():
    from sallm_server.engine import device_env

    assert device_env("CUDA1") == ({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}, "CUDA0")
    assert device_env("CUDA0,CUDA1")[1] == "CUDA0,CUDA1"
    assert device_env(None) == ({"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, None)
