"""M7: engine modules, and Neutrino-2 as the first."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from sallama import modules
from sallama.api import create_app
from sallama.config import ModelSettings, Settings, load_settings
from sallama.engine import EngineError, OutOfMemory
from sallama.manager import ModelManager
from sallama.neutrino import NeutrinoServer, adapt, timings
from sallama.store import MT_DRAFT, MT_MODEL, ModelNotFound

from helpers import GB, FakeGpuHost, add_model, model_store

NAME = "neutrino-2:latest"
WEIGHTS, DRAFT = b"w" * 5000, b"d" * 300


@pytest.fixture
def small(monkeypatch):
    """The catalog entry with small files."""
    entry = {**modules.MODELS["neutrino-2"], "files": [
        {"media": m, "repo": r, "name": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        for m, r, n, b in ((MT_MODEL, "o/m", "neutrino-2-server.weights", WEIGHTS),
                           (MT_DRAFT, "o/d", "neutrino-2-draft-server.weights", DRAFT))]}
    monkeypatch.setitem(modules.MODELS, "neutrino-2", entry)


@pytest.fixture
def env(tmp_path, small):
    settings = Settings(home=tmp_path)
    settings.modules.accept_licenses = ["neutrino"]
    store = model_store(tmp_path)
    python = modules.python(tmp_path, "neutrino")
    python.parent.mkdir(parents=True)
    python.write_text("")
    (modules.module_dir(tmp_path, "neutrino") / "VERSION").write_text("0.3.28\n")
    return settings, store


def pull(settings, store, handler=None, local=()):
    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(500))))
        async with client:
            return [e async for e in modules.pull(store, "neutrino-2", home=settings.home, client=client,
                                                  accepted=settings.modules.accept_licenses, local=list(local))]
    return asyncio.run(go())


def files(request):
    return httpx.Response(200, content=DRAFT if "draft" in str(request.url) else WEIGHTS)


# ── install and pull ─────────────────────────────────────────────────────────

def test_install_needs_the_licence_and_pins_the_version(tmp_path):
    ran = []

    def run(argv):
        ran.append(argv)
        python = modules.module_dir(tmp_path, "neutrino") / "venv-0.3.28" / "bin" / "python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("")
        return SimpleNamespace(returncode=0)

    with pytest.raises(EngineError, match="accept_licenses"):
        modules.install(tmp_path, "neutrino", [], run=run)
    assert ran == [] and modules.installed_version(tmp_path, "neutrino") is None
    assert modules.install(tmp_path, "neutrino", ["neutrino"], run=run) == "0.3.28"
    assert "fermion-research==0.3.28" in ran[-1]
    assert modules.installed_version(tmp_path, "neutrino") == "0.3.28"
    with pytest.raises(EngineError, match="unknown"):
        modules.install(tmp_path, "other", [], run=run)


def test_a_failed_install_keeps_the_old_environment(tmp_path):
    root = modules.module_dir(tmp_path, "neutrino")
    (root / "venv-0.1" / "bin").mkdir(parents=True)
    (root / "venv-0.1" / "bin" / "python").write_text("")
    (root / "venv").symlink_to("venv-0.1")
    (root / "VERSION").write_text("0.1")
    with pytest.raises(EngineError, match="failed"):
        modules.install(tmp_path, "neutrino", ["neutrino"], run=lambda a: SimpleNamespace(returncode=1))
    assert modules.installed_version(tmp_path, "neutrino") == "0.1"


def test_pull_download(env):
    settings, store = env
    events = pull(settings, store, files)
    assert events[-1] == {"status": "success"}
    model = store.get(NAME)
    assert model.size == 5300 and store.weights_path(model).read_bytes() == WEIGHTS
    assert store.draft_path(model).read_bytes() == DRAFT
    assert [e for e in pull(settings, store) if "copying" in e["status"]] == []  # nothing to fetch again
    store.delete(NAME)
    assert not store.has_blob("sha256:" + hashlib.sha256(WEIGHTS).hexdigest())


def test_pull_shares_local_files_unless_they_differ(env, tmp_path):
    settings, store = env
    local = tmp_path / "fermion"
    local.mkdir()
    (local / "neutrino-2-server.weights").write_bytes(WEIGHTS)
    (local / "neutrino-2-draft-server.weights").write_bytes(b"x" * len(DRAFT))
    asked = []

    def handler(request):
        asked.append(str(request.url))
        return files(request)

    pull(settings, store, handler, [local])
    assert len(asked) == 1 and "draft" in asked[0]
    assert store.draft_path(store.get(NAME)).read_bytes() == DRAFT


def test_pull_refuses_other_content_and_resumes(env):
    settings, store = env
    with pytest.raises(EngineError, match="SHA-256"):
        pull(settings, store, lambda r: httpx.Response(200, content=b"y" * len(WEIGHTS)))
    with pytest.raises(ModelNotFound):
        store.get(NAME)
    blob = store.blob_path("sha256:" + hashlib.sha256(WEIGHTS).hexdigest())
    blob.with_name(blob.name + "-partial").write_bytes(WEIGHTS[:2000])
    ranges = []

    def handler(request):
        if "draft" in str(request.url):
            return files(request)
        ranges.append(request.headers.get("range"))
        return httpx.Response(206, content=WEIGHTS[2000:])

    pull(settings, store, handler)
    assert ranges == ["bytes=2000-"] and blob.read_bytes() == WEIGHTS


def test_pull_needs_module_and_licence(env):
    settings, store = env
    settings.modules.accept_licenses = []
    with pytest.raises(EngineError, match="accept_licenses"):
        pull(settings, store, files)
    settings.modules.accept_licenses = ["neutrino"]
    modules.python(settings.home, "neutrino").unlink()
    with pytest.raises(EngineError, match="module install neutrino"):
        pull(settings, store, files)


def test_remove_waits_for_its_models(env):
    settings, store = env
    pull(settings, store, files)
    with pytest.raises(EngineError, match="sallama rm neutrino-2"):
        modules.remove(settings.home, store, "neutrino")
    store.delete(NAME)
    modules.remove(settings.home, store, "neutrino")
    assert not modules.module_dir(settings.home, "neutrino").exists()


def test_config(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("modules: {accept_licenses: [neutrino]}\n")
    assert load_settings(path).modules.accept_licenses == ["neutrino"]


# ── in the manager ───────────────────────────────────────────────────────────

@pytest.fixture
def pulled(env):
    settings, store = env
    pull(settings, store, files)
    host = FakeGpuHost({NAME: 9 * GB, "chat:7b": 10 * GB})
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)
    return settings, store, manager


def test_spec_and_estimate(pulled):
    settings, store, manager = pulled
    model = store.get(NAME)
    spec = manager.spec(model)
    assert (spec.kind, spec.ctx_size, spec.parallel, spec.backend) == ("completion", 131072, 1, "neutrino")
    assert spec.device == "CUDA0" and spec.slot_dir is None and not spec.own_slots and spec.draft
    need = manager.estimate(model, spec, [])
    assert 11.3e9 < need[0] < 11.7e9  # with what long prompts will add
    assert isinstance(manager._default_engine(spec), NeutrinoServer)
    assert not manager.may_offload(model) and not manager.cpu_allowed(model)
    settings.models[NAME] = ModelSettings(ctx_size=32768, device="CUDA1", draft=False)
    spec = manager.spec(model)
    assert spec.ctx_size == 32768 and spec.device == "CUDA1" and spec.draft is None
    assert manager.context_limit(model) == 131072


def test_show_and_placement(pulled):
    settings, store, manager = pulled
    add_model(store, "chat:7b", embedding=False)
    settings.scheduler.parking = settings.scheduler.affinity = False
    with TestClient(create_app(settings, store, manager)) as client:
        show = client.post("/api/show", json={"model": "neutrino-2"}).json()
        assert show["capabilities"] == ["completion", "tools", "thinking"]
        assert show["context_window"] == show["context_window_max"] == 131072
        assert show["details"]["family"] == "neutrino"


def test_room_for_growth_is_kept_free(pulled):
    settings, store, manager = pulled

    async def go():
        async with manager.use(NAME):
            pass
        gpus = manager._gpu_reader()
        assert 1.4e9 < manager.outstanding_work(gpus)[0] < 1.6e9
        free, _ = manager.free_for_decision(gpus)
        assert free[0] < gpus[0]["total"] - gpus[0]["used"] - 1.4e9
        await manager.shutdown()

    asyncio.run(go())


# ── engine ───────────────────────────────────────────────────────────────────

def test_command_line_and_environment(pulled):
    settings, store, manager = pulled
    engine = NeutrinoServer(manager.spec(store.get(NAME)), settings, settings.logs_dir)
    argv = engine.argv(9)
    assert Path(argv[0]).name == "fermion" and argv[1:3] == ["serve", "neutrino-2"]
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--ctx") + 1] == "131072"
    assert argv[argv.index("--kv") + 1] == "compact" and "--no-spec" not in argv
    env = engine.env()
    folder = Path(env["FERMION_MODEL_DIR"])
    assert (folder / "neutrino-2-server.weights").read_bytes() == WEIGHTS and env["HF_HUB_OFFLINE"] == "1"
    settings.modules.accept_licenses = []
    with pytest.raises(EngineError, match="accept_licenses"):
        NeutrinoServer(engine.spec, settings, settings.logs_dir).argv(9)


def test_request_translation():
    up = adapt({"messages": [], "id_slot": 1, "top_k": 40, "max_tokens": -1, "seed": -1, "temperature": 3,
                "chat_template_kwargs": {"enable_thinking": False}})
    assert up == {"messages": [], "temperature": 2.0, "reasoning_effort": "none"}
    assert adapt({"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "max"}}) == {
        "reasoning_effort": "high"}
    assert adapt({"chat_template_kwargs": {"enable_thinking": True}}) == {}
    assert adapt({"n_predict": 5}) == {"max_tokens": 5}


def test_timings_from_usage():
    t = timings({"prompt_tokens": 100, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 80}}, 0.5, 2.0)
    assert (t["prompt_n"], t["cache_n"], t["prompt_ms"], t["predicted_per_second"]) == (20, 80, 500.0, 25.0)


def test_stream_gains_timings_and_errors_are_ours(pulled):
    settings, store, manager = pulled
    engine = NeutrinoServer(manager.spec(store.get(NAME)), settings, settings.logs_dir)
    events = [{"choices": [{"delta": {"content": "hé"}}]},
              {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}]
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"max_seq": 65536})
        return httpx.Response(200, text=sse)

    async def go():
        engine._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://x")
        async with engine.stream("/v1/chat/completions", {"messages": []}) as resp:
            raw = b"".join([c async for c in resp.aiter_raw()]).decode()
        lines = [json.loads(l[5:]) for l in raw.splitlines() if l.startswith("data:") and "DONE" not in l]
        assert lines[0] == events[0] and lines[1]["timings"]["prompt_n"] == 9 and raw.endswith("data: [DONE]\n\n")
        engine.proc = SimpleNamespace(returncode=None, pid=1)
        with pytest.raises(OutOfMemory, match="65536"):  # it took less context than asked
            await engine._wait_ready(5)

    asyncio.run(go())
    assert isinstance(engine.load_failed(1, "Not enough free GPU memory: needs 8 GB"), OutOfMemory)
    assert not isinstance(engine.load_failed(1, "ImportError: x"), OutOfMemory)


# ── specialised models ───────────────────────────────────────────────────────

def test_auto_substitution_leaves_medical_models_out(tmp_path):
    settings = Settings(home=tmp_path)
    settings.scheduler.parking = settings.scheduler.affinity = False
    store = model_store(tmp_path)
    for name in ("gemma4:26b", "medgemma2:26b", "gemma4:4b"):
        add_model(store, name, embedding=False, arch="gemma4")
    host = FakeGpuHost({n: GB for n in ("gemma4:26b", "medgemma2:26b", "gemma4:4b")})
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)
    for name in ("gemma4:26b", "medgemma2:26b"):
        settings.models[name] = ModelSettings(substitutes=["auto"])

    async def go():
        for name in ("medgemma2:26b", "gemma4:4b"):
            async with manager.use(name):
                pass
        assert manager.substitute_candidates(store.get("gemma4:26b")) == ["gemma4:4b"]
        assert manager.substitute_candidates(store.get("medgemma2:26b")) == []
        settings.models["medgemma2:26b"] = ModelSettings(substitutes=["gemma4:4b"])
        assert manager.substitute_candidates(store.get("medgemma2:26b")) == ["gemma4:4b"]
        await manager.shutdown()

    asyncio.run(go())
