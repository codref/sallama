from __future__ import annotations

import contextlib
import json
import time

import pytest
from fastapi.testclient import TestClient

from sallm_server import chat
from sallm_server.api import create_app
from sallm_server.config import Settings
from sallm_server.engine import ModelSpec, UpstreamError, build_argv
from sallm_server.manager import ModelManager

from helpers import add_model, model_store

TEMPLATE = "{% if tools %}...{% endif %}{% if enable_thinking %}<think>{% endif %}"

# A reply as llama-server streams it: thinking, text, a tool call split over
# two chunks, then usage and timings.
EVENTS = [
    {"choices": [{"index": 0, "delta": {"reasoning_content": "hmm"}}]},
    {"choices": [{"index": 0, "delta": {"content": "Hel"}}]},
    {"choices": [{"index": 0, "delta": {"content": "lo"}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"ci"}}
    ]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": "ty\": \"Turin\"}"}}
    ]}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 7},
     "timings": {"cache_n": 30, "prompt_n": 10, "prompt_ms": 12.5, "predicted_n": 7, "predicted_ms": 50.0}},
]


class FakeResponse:
    def __init__(self, events):
        self.lines = [f"data: {json.dumps(e)}" for e in events] + ["data: [DONE]"]

    async def aiter_lines(self):
        for line in self.lines:
            yield line
            yield ""

    async def aiter_raw(self):
        for line in self.lines:
            yield (line + "\n\n").encode()


class ChatEngine:
    """Stands in for llama-server; records every request body."""

    instances: list["ChatEngine"] = []
    events = EVENTS
    fail: UpstreamError | None = None

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.alive = False
        self.pid = None
        self.loaded_at = 0.0
        self.load_seconds = 0.0
        self.bodies: list[tuple[str, dict]] = []
        ChatEngine.instances.append(self)

    async def start(self):
        self.alive, self.loaded_at, self.load_seconds = True, time.time(), 0.25

    async def stop(self):
        self.alive = False

    async def request(self, path, body):
        self.bodies.append((path, body))
        if ChatEngine.fail:
            raise ChatEngine.fail
        return {"object": "chat.completion", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    @contextlib.asynccontextmanager
    async def stream(self, path, body):
        self.bodies.append((path, body))
        if ChatEngine.fail:
            raise ChatEngine.fail
        yield FakeResponse(ChatEngine.events)

    @property
    def last(self) -> tuple[str, dict]:
        return self.bodies[-1]


@pytest.fixture
def client(tmp_path):
    ChatEngine.instances.clear()
    ChatEngine.events = EVENTS
    ChatEngine.fail = None
    settings = Settings(home=tmp_path)
    store = model_store(tmp_path)
    add_model(store, "chat:7b", embedding=False, chat_template=TEMPLATE, system="You are terse.")
    add_model(store, "emb:1", embedding=True)
    manager = ModelManager(settings, store, engine_factory=ChatEngine)
    with TestClient(create_app(settings, store, manager)) as c:
        yield c


def engine() -> ChatEngine:
    return ChatEngine.instances[-1]


def ndjson(resp) -> list[dict]:
    return [json.loads(line) for line in resp.text.splitlines() if line]


# ── /api/chat ────────────────────────────────────────────────────────────────

def test_chat_stream(client):
    r = client.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    chunks = ndjson(r)
    assert chunks[0]["message"] == {"role": "assistant", "content": "", "thinking": "hmm"}
    assert [c["message"]["content"] for c in chunks[1:3]] == ["Hel", "lo"]
    tool_chunk = chunks[-2]
    assert tool_chunk["message"]["tool_calls"] == [
        {"function": {"index": 0, "name": "get_weather", "arguments": {"city": "Turin"}}, "id": "c1"}
    ]
    final = chunks[-1]
    assert final["done"] is True and final["done_reason"] == "stop"
    assert final["prompt_eval_count"] == 40 and final["eval_count"] == 7
    assert final["prompt_cache_count"] == 30
    assert final["prompt_eval_duration"] == 12_500_000
    assert final["load_duration"] == 250_000_000
    assert all(not c["done"] for c in chunks[:-1])


def test_chat_whole(client):
    r = client.post("/api/chat", json={"model": "chat:7b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
    body = r.json()
    assert body["message"]["content"] == "Hello"
    assert body["message"]["thinking"] == "hmm"
    assert body["message"]["tool_calls"][0]["function"]["arguments"] == {"city": "Turin"}
    assert body["done"] is True


def test_chat_request_mapping(client):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    client.post("/api/chat", json={
        "model": "chat:7b",
        "think": False,
        "format": "json",
        "tools": tools,
        "options": {"num_predict": 64, "temperature": 0, "seed": 7, "num_ctx": 99999},
        "messages": [
            {"role": "user", "content": "look", "images": ["iVBORw0KGgoAAAANSUhEUg=="]},
            {"role": "assistant", "content": "", "thinking": "t",
             "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
            {"role": "tool", "content": "42", "tool_name": "f"},
        ],
    })
    path, up = engine().last
    assert path == "/v1/chat/completions"
    assert up["stream"] is True and up["stream_options"] == {"include_usage": True}
    assert up["chat_template_kwargs"] == {"enable_thinking": False}
    assert up["response_format"] == {"type": "json_object"}
    assert up["tools"] == tools
    assert (up["max_tokens"], up["temperature"], up["seed"]) == (64, 0, 7)
    assert "num_ctx" not in up and "n_ctx" not in up
    system, user, assistant, tool = up["messages"]
    assert system == {"role": "system", "content": "You are terse."}  # Modelfile SYSTEM
    assert user["content"][0] == {"type": "text", "text": "look"}
    assert user["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert assistant["reasoning_content"] == "t"
    assert assistant["tool_calls"][0]["function"] == {"name": "f", "arguments": "{\"a\": 1}"}
    assert tool["name"] == "f"


def test_modelfile_params_are_defaults(client):
    client.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    up = engine().last[1]
    assert up["temperature"] == 0.6 and up["stop"] == ["<|im_end|>"]
    assert "chat_template_kwargs" not in up  # think unset: template default


def test_own_system_message_kept(client):
    client.post("/api/chat", json={"model": "chat:7b", "messages": [
        {"role": "system", "content": "mine"}, {"role": "user", "content": "x"}]})
    assert [m["content"] for m in engine().last[1]["messages"]] == ["mine", "x"]


def test_format_schema(client):
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    client.post("/api/chat", json={"model": "chat:7b", "format": schema, "messages": [{"role": "user", "content": "x"}]})
    assert engine().last[1]["response_format"] == {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}


def test_empty_messages_loads_and_unloads(client):
    r = client.post("/api/chat", json={"model": "chat:7b", "messages": []})
    assert r.json()["done_reason"] == "load"
    assert engine().bodies == []
    assert [m["name"] for m in client.get("/api/ps").json()["models"]] == ["chat:7b"]
    r = client.post("/api/chat", json={"model": "chat:7b", "keep_alive": 0})
    assert r.json()["done_reason"] == "unload"
    assert client.get("/api/ps").json()["models"] == []


def test_upstream_error_before_stream(client):
    ChatEngine.fail = UpstreamError(400, "the request exceeds the available context size")
    r = client.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
    assert "context size" in r.json()["error"]
    r = client.post("/v1/chat/completions", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
    assert "context size" in r.json()["error"]["message"]


def test_embedding_model_refuses_chat(client):
    r = client.post("/api/chat", json={"model": "emb:1", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
    assert ChatEngine.instances == []


def test_length_done_reason(client):
    ChatEngine.events = [
        {"choices": [{"index": 0, "delta": {"content": "a"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
    ]
    r = client.post("/api/chat", json={"model": "chat:7b", "stream": False, "messages": [{"role": "user", "content": "x"}]})
    assert r.json()["done_reason"] == "length"


# ── /api/generate ────────────────────────────────────────────────────────────

def test_generate(client):
    r = client.post("/api/generate", json={"model": "chat:7b", "prompt": "hi", "system": "be brief", "stream": False, "think": True})
    body = r.json()
    assert body["response"] == "Hello" and body["thinking"] == "hmm"
    path, up = engine().last
    assert path == "/v1/chat/completions"
    assert up["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    assert up["chat_template_kwargs"] == {"enable_thinking": True}


def test_generate_raw_uses_completions(client):
    ChatEngine.events = [{"choices": [{"index": 0, "text": "raw out", "finish_reason": "stop"}]}]
    r = client.post("/api/generate", json={"model": "chat:7b", "prompt": "<s>x", "raw": True, "stream": False})
    assert r.json()["response"] == "raw out"
    path, up = engine().last
    assert path == "/v1/completions" and up["prompt"] == "<s>x"


def test_generate_stream_and_load(client):
    chunks = ndjson(client.post("/api/generate", json={"model": "chat:7b", "prompt": "hi"}))
    assert "".join(c["response"] for c in chunks) == "Hello"
    assert chunks[-1]["done"] is True
    assert client.post("/api/generate", json={"model": "chat:7b"}).json()["done_reason"] == "load"
    assert client.post("/api/generate", json={"model": "chat:7b", "prompt": "x", "suffix": "y"}).status_code == 400


# ── /v1 ──────────────────────────────────────────────────────────────────────

def test_v1_passthrough(client):
    r = client.post("/v1/chat/completions", json={
        "model": "chat:7b", "messages": [{"role": "user", "content": "x"}],
        "temperature": 0.1, "reasoning": {"effort": "none", "enabled": False}, "keep_alive": "5m",
    })
    assert r.json()["choices"][0]["message"]["content"] == "ok"
    path, up = engine().last
    assert path == "/v1/chat/completions"
    assert up["temperature"] == 0.1  # caller wins over Modelfile default
    assert up["stop"] == ["<|im_end|>"]
    assert up["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning" not in up and "keep_alive" not in up
    assert up["messages"][0] == {"role": "system", "content": "You are terse."}


def test_v1_stream_is_raw_sse(client):
    r = client.post("/v1/chat/completions", json={"model": "chat:7b", "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.rstrip().endswith("data: [DONE]")
    assert r.text.count("data: ") == len(EVENTS) + 1


def test_v1_completions(client):
    client.post("/v1/completions", json={"model": "chat:7b", "prompt": "x"})
    path, up = engine().last
    assert path == "/v1/completions" and "messages" not in up


def test_show_capabilities(client):
    caps = client.post("/api/show", json={"model": "chat:7b"}).json()["capabilities"]
    assert caps == ["completion", "tools", "thinking"]


# ── chat.py helpers ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("think, expected", [
    (None, {}), (True, {"enable_thinking": True}), (False, {"enable_thinking": False}),
    ("high", {"enable_thinking": True, "reasoning_effort": "high"}), ("none", {"enable_thinking": False}),
])
def test_think_kwargs(think, expected):
    assert chat.think_kwargs(think) == expected


def test_think_kwargs_rejects_garbage():
    with pytest.raises(ValueError):
        chat.think_kwargs("very")


@pytest.mark.parametrize("body, expected", [
    ({}, None), ({"think": False}, False), ({"reasoning_effort": "low"}, "low"),
    ({"reasoning": {"effort": "none", "enabled": False}}, False),
    ({"reasoning": {"effort": "medium"}}, "medium"), ({"reasoning": {}}, True),
])
def test_openai_think(body, expected):
    assert chat.openai_think(body) == expected


def test_image_mime():
    assert chat.image_part("/9j/4AAQSkZJRg==")["image_url"]["url"].startswith("data:image/jpeg;")


def test_chat_argv(tmp_path):
    spec = ModelSpec(name="c:1", kind="completion", weights=tmp_path / "w", ctx_size=32768, parallel=2, device="CUDA0")
    argv = build_argv(spec, "llama-server", 1)
    assert "--kv-unified" in argv and "--jinja" in argv and "--embeddings" not in argv
    assert spec.ctx_per_slot == 32768


def test_chat_defaults():
    ms = Settings().model_settings("any:1", "completion")
    assert (ms.device, ms.ctx_size, ms.parallel) == ("CUDA0", 32768, 2)
    assert "--checkpoint-min-step" in ms.extra_args


def test_other_v1_paths_are_forwarded(client):
    r = client.post("/v1/systemone", json={"model": "chat:7b", "input": "x", "keep_alive": 0})
    assert r.status_code == 200
    path, up = engine().last
    assert path == "/v1/systemone" and up == {"model": "chat:7b", "input": "x"}


def test_draft_layer_is_attached(tmp_path):
    from sallm_server.store import MT_DRAFT
    from helpers import manifest_bytes, make_gguf
    from sallm_server.names import ModelName
    from sallm_server.store import MT_MODEL, MT_PARAMS

    settings = Settings(home=tmp_path)
    store = model_store(tmp_path)
    meta = {"general.architecture": "gemma4", "gemma4.context_length": 8192}
    layers = [(MT_MODEL, make_gguf(meta)), (MT_DRAFT, make_gguf({"general.architecture": "gemma4-assistant"})),
              (MT_PARAMS, json.dumps({"draft_num_predict": 3}).encode())]
    store.write_manifest(ModelName.parse("g:26b"), manifest_bytes(store, layers, {"model_format": "gguf"}))
    manager = ModelManager(settings, store)
    spec = manager.spec(store.get("g:26b"))
    argv = build_argv(spec, "llama-server", 1)
    assert argv[argv.index("--model-draft") + 1] == str(store.draft_path(store.get("g:26b")))
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "3"
    settings.models["g:26b"] = __import__("sallm_server.config", fromlist=["ModelSettings"]).ModelSettings(draft=False)
    assert "--model-draft" not in build_argv(manager.spec(store.get("g:26b")), "llama-server", 1)


def test_context_window_reported(client):
    show = client.post("/api/show", json={"model": "chat:7b"}).json()
    assert show["context_window"] == 32768  # served (default 32k), before any load
    assert "num_ctx 32768" in show["parameters"].splitlines()
    assert show["model_info"]["qwen3.context_length"] == 32768  # trained length kept
    msgs = [{"role": "user", "content": "hi"}]
    for stream in (False, True):
        r = client.post("/api/chat", json={"model": "chat:7b", "messages": msgs, "stream": stream})
        assert r.headers["x-context-window"] == "32768"
        r = client.post("/v1/chat/completions", json={"model": "chat:7b", "messages": msgs, "stream": stream})
        assert r.headers["x-context-window"] == "32768"
    emb = client.post("/api/show", json={"model": "emb:1"}).json()
    assert emb["context_window"] < 32768  # embedding context is split per slot
