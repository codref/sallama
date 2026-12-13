from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from sallm_server import config_edit
from sallm_server.admin import create_admin_app
from sallm_server.api import create_app
from sallm_server.config import Settings, load_settings
from sallm_server.manager import ModelManager
from sallm_server.stats import Stats

from helpers import add_model, model_store
from test_chat import ChatEngine


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("sallm_server.admin.gpu_status", lambda: [])
    ChatEngine.instances.clear()
    ChatEngine.fail = None
    config = tmp_path / "config.yaml"
    config.write_text("# keep me\nmodels:\n  \"chat:7b\":\n    ctx_size: 4096  # small\n")
    settings = load_settings(config)
    settings.home = settings.cli_overrides["home"] = tmp_path
    store = model_store(tmp_path)
    add_model(store, "chat:7b", embedding=False)
    add_model(store, "emb:1")
    manager = ModelManager(settings, store, engine_factory=ChatEngine)
    api = TestClient(create_app(settings, store, manager))
    admin = TestClient(create_admin_app(settings, store, manager))
    with api:
        yield api, admin, settings, manager


def test_state_and_models(env):
    api, admin, settings, manager = env
    api.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    st = admin.get("/admin/state").json()
    [loaded] = st["loaded"]
    assert loaded["name"] == "chat:7b" and loaded["ctx_size"] == 4096
    assert loaded["reuse_pct"] == 75.0  # 30 of 40 tokens in the fake reply
    assert loaded["tok_s"] == 140.0
    assert st["recent"]["requests"] == 1 and st["recent"]["loads"] == 1
    models = {m["name"]: m for m in admin.get("/admin/models").json()["models"]}
    assert models["chat:7b"]["overrides"] == {"ctx_size": 4096}
    assert models["chat:7b"]["loaded"] is True
    assert models["emb:1"]["settings"]["device"] == "CUDA1"


def test_set_saves_and_flags_restart(env):
    api, admin, settings, manager = env
    admin.post("/admin/load", json={"model": "chat:7b"})
    r = admin.post("/admin/set", json={"model": "chat:7b", "key": "ctx_size", "value": "8k"}).json()
    assert r["value"] == 8192 and r["applies"] == "next_load" and r["pending_restart"] is True
    text = settings.config_path.read_text()
    assert "# keep me" in text and "# small" in text and "8192" in text
    assert admin.get("/admin/state").json()["loaded"][0]["pending_restart"] is True
    assert admin.post("/admin/reload", json={"model": "chat:7b"}).json()["reloaded"] is True
    assert ChatEngine.instances[-1].spec.ctx_size == 8192
    assert admin.get("/admin/state").json()["loaded"][0]["pending_restart"] is False


def test_keep_alive_applies_now(env):
    api, admin, settings, manager = env
    admin.post("/admin/load", json={"model": "chat:7b"})
    admin.post("/admin/set", json={"model": "chat:7b", "key": "keep_alive", "value": "-1"})
    assert admin.get("/admin/state").json()["loaded"][0]["expires_at"] is None


def test_set_rejects_bad_values(env):
    api, admin, settings, manager = env
    before = settings.config_path.read_text()
    for key, value in [("device", "GPU0"), ("ctx_size", "lots"), ("parallel", "99"), ("keep_alive", "soon"), ("nope", 1)]:
        r = admin.post("/admin/set", json={"model": "chat:7b", "key": key, "value": value})
        assert r.status_code == 400, (key, r.text)
    assert settings.config_path.read_text() == before
    assert admin.post("/admin/set", json={"model": "missing:1", "key": "device", "value": "CUDA0"}).status_code == 404


def test_unset_removes_entry(env):
    api, admin, settings, manager = env
    admin.post("/admin/set", json={"model": "chat:7b", "key": "ctx_size", "value": None})
    assert "chat:7b" not in settings.config_path.read_text()
    assert "chat:7b" not in settings.models


def test_hand_edit_and_reload(env):
    api, admin, settings, manager = env
    admin.post("/admin/load", json={"model": "chat:7b"})
    settings.config_path.write_text('models:\n  "chat:7b":\n    device: CUDA1\nport: 9999\n')
    r = admin.post("/admin/config/reload").json()
    assert r["pending_restart"] == ["chat:7b"]
    assert r["server_restart_needed"] == ["port"]
    assert settings.port != 9999  # not applied live


def test_unload_delete_and_logs(env, tmp_path):
    api, admin, settings, manager = env
    admin.post("/admin/load", json={"model": "chat:7b"})
    assert admin.post("/admin/unload", json={"model": "chat:7b"}).json()["unloaded"] is True
    assert admin.post("/admin/unload", json={"model": "chat:7b"}).json()["unloaded"] is False
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    (settings.logs_dir / "chat_7b.log").write_text("\n".join(f"line {i}" for i in range(500)))
    assert admin.get("/admin/logs", params={"model": "chat:7b", "lines": 3}).json()["lines"] == [
        "line 497", "line 498", "line 499"]
    assert admin.post("/admin/delete", json={"model": "emb:1"}).json()["deleted"] is True
    assert [m["name"] for m in admin.get("/admin/models").json()["models"]] == ["chat:7b"]


def test_failed_load_is_counted(env):
    api, admin, settings, manager = env

    async def broken(self):
        raise RuntimeError("no GPU")

    ChatEngine.start, original = broken, ChatEngine.start
    try:
        assert admin.post("/admin/load", json={"model": "chat:7b"}).status_code == 500
    except RuntimeError:
        pass
    finally:
        ChatEngine.start = original
    assert manager.stats.summary()["failed_loads"] == 1


def test_validate():
    v = config_edit.validate
    assert v("device", "1") == "CUDA1" and v("device", "both") == "CUDA0,CUDA1"
    assert v("ctx_size", "16k") == 16384 and v("parallel", 3) == 3
    assert v("keep_alive", "30m") == "30m" and v("keep_alive", -1) == -1
    assert v("extra_args", "--foo 1") == ["--foo", "1"]
    assert v("device", "default") is None


def test_settings_keep_alive_default_and_override():
    s = Settings()
    assert s.model_settings("x:1", "completion").keep_alive == 1800
    s.completion_defaults.keep_alive = 60
    assert s.model_settings("x:1", "completion").keep_alive == 60


def test_stats_window():
    st = Stats()
    st.request("m", prompt_tokens=100, cached_tokens=80, gen_tokens=50, gen_ms=500)
    st.request("m", ok=False, error="boom")
    st.load("m", 2.5)
    st.unload("m", "evicted for x")
    assert st.summary() == {"window_s": 300, "requests": 2, "failed": 1, "loads": 1,
                            "load_seconds": 2.5, "failed_loads": 0, "unloads": 1, "evictions": 1}
    assert st.per_model("m")["reuse_pct"] == 80.0 and st.per_model("m")["tok_s"] == 100.0


def test_tui_against_fake_server(env):
    """Drive the UI headless: tables fill, edit saves, keys don't crash."""
    from textual.widgets import Input, TabbedContent

    from sallm_server.tui import AskText, EditModel, SallmTop

    api, admin, settings, manager = env
    transport = httpx.ASGITransport(app=admin.app)

    async def go():
        app = SallmTop(settings, transport=transport)
        async with app.run_test(size=(140, 30)) as pilot:

            async def until(cond, what, timeout=10.0):
                deadline = asyncio.get_running_loop().time() + timeout
                while not cond():
                    assert asyncio.get_running_loop().time() < deadline, f"timed out: {what}"
                    await pilot.pause(0.05)

            await pilot.press("l")  # overview is empty: no-op
            await pilot.press("2")
            store = app.query_one("#store")
            await until(lambda: store.row_count == 2, "models listed")
            await pilot.press("l")
            await until(lambda: [i.model.name.display for i in manager.running()] == ["chat:7b"], "loaded")
            await pilot.press("e")
            await until(lambda: isinstance(app.screen, EditModel), "edit dialog")
            app.screen.query_one("#f_parallel").value = "1"
            await pilot.click("#save")
            await until(lambda: "chat:7b" in settings.models and settings.models["chat:7b"].parallel == 1, "saved")
            await pilot.press("P")
            await until(lambda: settings.models["chat:7b"].pin is True, "pinned")
            await pilot.press("1")
            await until(lambda: app.query_one("#loaded").row_count == 1, "overview row")
            await pilot.press("3")
            await until(lambda: app.query_one("#reqs").row_count >= 0 and
                        app.query_one(TabbedContent).active == "requests", "requests tab")
            await pilot.press("4")
            await until(lambda: app.query_one("#knobs").row_count == 11, "scheduler knobs")
            app.query_one("#knobs").focus()
            app.query_one("#knobs").move_cursor(row=2)  # cooldown
            await pilot.press("e")
            await until(lambda: isinstance(app.screen, AskText), "knob dialog")
            app.screen.query_one(Input).value = "5m"
            await pilot.press("enter")
            await until(lambda: settings.scheduler.cooldown == 300, "cooldown saved")
            await pilot.press("a")
            await until(lambda: isinstance(app.screen, AskText), "rule dialog")
            app.screen.query_one(Input).value = "client=pawn* priority=batch"
            await pilot.press("enter")
            await until(lambda: app.query_one("#rules").row_count == 1, "rule listed")
            await pilot.press("5")
            await pilot.pause(0.2)

    asyncio.run(go())


def test_big_model_uses_both_gpus(env):
    api, admin, settings, manager = env
    settings.single_gpu_max_bytes = 10  # every test model is "big"
    m = manager.store.get("chat:7b")
    assert manager.spec(m).device == "CUDA0,CUDA1"
    assert manager.spec(manager.store.get("emb:1")).device == "CUDA1"  # embeddings never
    admin.post("/admin/set", json={"model": "chat:7b", "key": "device", "value": "CUDA1"})
    assert manager.spec(m).device == "CUDA1"  # own setting wins


def test_load_error_is_short_and_detects_oom():
    from sallm_server.engine import OutOfMemory, load_error

    tail = ("0.00.05 I srv load_model: loading model 'x'\n"
            "0.00.75 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 12380.03 MiB on device 0: "
            "cudaMalloc failed: out of memory\n"
            "0.00.92 E llama_model_load: error loading model: unable to allocate CUDA0 buffer\n")
    err = load_error("gemma4:26b", 1, tail)
    assert isinstance(err, OutOfMemory)
    assert "does not fit" in str(err) and "unable to allocate CUDA0 buffer" in str(err)
    assert "I srv" not in str(err)
    crash = ("0.1 E ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory\n"
             "ggml-backend.cpp:329: GGML_ASSERT(buffer) failed\n" + "#3 0x7f in ggml_abort ()\n" * 80)
    assert isinstance(load_error("qwen4:35b-a3b", -6, crash), OutOfMemory)
    other = load_error("m", 1, "0.1 E main: unknown model architecture: 'foo'\n")
    assert not isinstance(other, OutOfMemory) and "unknown model architecture" in str(other)


def test_evicts_idle_models_when_out_of_memory(env, monkeypatch):
    """A GPU 'fits' two models: loading a third unloads the largest idle one."""
    from sallm_server.engine import OutOfMemory

    api, admin, settings, manager = env
    settings.scheduler.load_wait = 0.3  # busy models: wait briefly, then fail
    store = manager.store
    add_model(store, "big:30b", embedding=False)
    add_model(store, "other:7b", embedding=False)
    original = ChatEngine.start

    async def start(self):
        if sum(1 for e in ChatEngine.instances if e.alive) >= 2:
            raise OutOfMemory(f"{self.spec.name} does not fit")
        await original(self)

    from sallm_server.store import Model

    monkeypatch.setattr(Model, "size", property(lambda m: 10**12 if m.name.display == "big:30b" else 10**6))
    ChatEngine.start = start
    try:
        for name in ("emb:1", "big:30b"):
            admin.post("/admin/load", json={"model": name})
        r = admin.post("/admin/load", json={"model": "other:7b"})
        assert r.status_code == 200, r.text
        running = sorted(i.model.name.display for i in manager.running())
        assert running == ["emb:1", "other:7b"]  # big one went, embedder stayed
        # Nothing idle left that helps: a busy model is never unloaded.
        manager._loaded["other:7b"].inflight = 1
        manager._loaded["emb:1"].inflight = 1
        r = admin.post("/admin/load", json={"model": "chat:7b"})
        assert r.status_code == 500 and "does not fit" in r.json()["error"]
        assert manager.stats.summary()["failed_loads"] == 1
    finally:
        ChatEngine.start = original


def test_loading_engine_is_not_another_process(env, monkeypatch):
    """A child engine still loading (no row with a pid yet) shows as starting."""
    import os

    _api, admin, _settings, _manager = env
    gpu = {"index": 0, "name": "RTX", "used": 12 << 30, "total": 16 << 30, "util": 0, "temp": 40,
           "pids": {111: 9 << 30, 222: 3 << 30}}
    monkeypatch.setattr("sallm_server.admin.gpu_status", lambda: [dict(gpu, pids=dict(gpu["pids"]))])
    monkeypatch.setattr("sallm_server.admin.parent_pid", lambda pid: os.getpid() if pid == 111 else 1)
    [g] = admin.get("/admin/state").json()["gpus"]
    assert g["starting"] == 9 << 30 and g["others"] == 3 << 30


def test_parent_pid_reads_proc():
    import os

    from sallm_server.admin import parent_pid

    assert parent_pid(os.getpid()) == os.getppid()
    assert parent_pid(2**30) == 0
