from __future__ import annotations

import asyncio
import contextlib
import time

import pytest
from fastapi.testclient import TestClient

from sallm_server import config_edit
from sallm_server.admin import create_admin_app
from sallm_server.api import create_app
from sallm_server.config import load_settings
from sallm_server.cooldown import Parking, resident_fraction
from sallm_server.manager import ModelManager
from sallm_server.scheduler import (
    PriorityGate, Resident, Rule, choose_victims, classify, devices_of, estimate_vram, eviction_score, kv_bytes,
)

from helpers import add_model, model_store
from test_chat import ChatEngine

GB = 10**9


# ── pure rules ───────────────────────────────────────────────────────────────

def test_classify_order():
    rules = [Rule.parse({"model": "emb:*", "priority": "batch"}),
             Rule.parse({"client": "pawn-mem*", "priority": "helper"}),
             Rule.parse({"user_agent": "litellm*", "priority": "interactive"})]
    c = lambda **kw: classify(rules, **{"header": None, **kw})  # noqa: E731
    assert c(model="emb:1") == "batch"
    assert c(model="emb:1", client="pawn-memory") == "helper"  # client rules before model rules
    assert c(model="emb:1", user_agent="litellm/1.2") == "interactive"
    assert c(model="emb:1", header="speech") == "speech"  # header wins
    assert c(model="chat:7b") == "interactive"  # default
    assert c(model="chat:7b", model_priority="helper") == "helper"
    assert c(model="chat:7b", header="nonsense", default="batch") == "batch"


def test_rule_parse_rejects():
    for raw in ({"priority": "batch"}, {"client": "x"}, {"client": "x", "priority": "urgent"},
                {"client": "x", "priority": "batch", "colour": "red"}, "client=x"):
        with pytest.raises(ValueError):
            Rule.parse(raw)


def test_gate_orders_by_class_then_arrival():
    async def go():
        gate = PriorityGate(1)
        await gate.acquire("batch")  # held
        order = []

        async def wait(p, tag):
            await gate.acquire(p)
            order.append(tag)

        tasks = [asyncio.create_task(wait(p, t)) for p, t in
                 (("batch", "b1"), ("helper", "h1"), ("interactive", "i1"), ("batch", "b2"), ("interactive", "i2"))]
        await asyncio.sleep(0)
        assert [p for p, _ in gate.waiting()] == ["interactive", "interactive", "helper", "batch", "batch"]
        tasks[2].cancel()  # i1 gives up while queued
        await asyncio.sleep(0)
        for _ in range(4):
            gate.release()
            await asyncio.sleep(0)
        await asyncio.gather(*tasks, return_exceptions=True)
        assert order == ["i2", "h1", "b1", "b2"]

    asyncio.run(go())


GEMMA = {  # gemma4:26b's attention layout (from its GGUF)
    "general.architecture": "gemma4", "gemma4.block_count": 30, "gemma4.embedding_length": 2816,
    "gemma4.attention.head_count": 16, "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 2] * 5,
    "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
    "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256,
    "gemma4.attention.sliding_window": 1024, "gemma4.attention.sliding_window_pattern": [True] * 5 + [False],
}


def test_kv_estimate():
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    full = 5 * 32768 * 2 * 1024 * 34 / 32
    swa = 25 * (1024 * 2 + 512) * 8 * 512 * 34 / 32
    assert kv_bytes(GEMMA, 32768, 2, q8) == int(full + swa)  # ~0.63 GB, not 30 full layers
    plain = {"general.architecture": "qwen3", "qwen3.block_count": 28, "qwen3.attention.head_count_kv": 8,
             "qwen3.attention.head_count": 16, "qwen3.attention.key_length": 128}
    assert kv_bytes(plain, 8192, 1, []) == 28 * 8192 * 8 * 256 * 2
    need = estimate_vram(plain, weights=10 * GB, extras=0, ctx=8192, parallel=1, extra_args=["--tensor-split", "70,30"],
                         devices=[0, 1], totals={0: 16 * GB, 1: 16 * GB})
    assert need[0] > 2 * need[1] > 0
    assert devices_of("CUDA1") == [1] and devices_of(None) == [0, 1]


def _r(name, gb, *, gpus=(0,), age=600, idle=600, rate=0.0, top="batch", reload=5.0, **kw):
    now = time.time()
    return Resident(name, {g: int(gb * GB / len(gpus)) for g in gpus}, now - age, now - idle, rate, top, reload, **kw)


def test_choose_victims():
    now = time.time()
    free = {0: 2 * GB}
    small_busy = _r("emb", 2, rate=0.5, top="batch")
    chat = _r("chat", 12, idle=5, rate=0.05, top="interactive")
    helper = _r("helper", 6, idle=900)
    assert eviction_score(helper, now) < eviction_score(chat, now)
    c = choose_victims({0: 7 * GB}, free, [small_busy, chat, helper], now)
    assert c.victims == ["helper"] and c.enough
    # Pinned, busy and just-loaded models stay; the result says it won't fit.
    c = choose_victims({0: 15 * GB}, free, [_r("p", 12, pinned=True), _r("b", 2, busy=True), _r("y", 2, age=5, top="interactive")], now)
    assert c.victims == [] and not c.enough and set(c.blocked) == {"p", "b", "y"}
    # ... unless the request outranks what the young model serves.
    c = choose_victims({0: 4 * GB}, free, [_r("y", 2, age=5, top="batch")], now, priority="interactive")
    assert c.victims == ["y"]
    # Models on other GPUs are never touched; already fits: nothing to do.
    assert choose_victims({1: 4 * GB}, {1: 1 * GB}, [_r("x", 5, gpus=(0,))], now).victims == []
    assert choose_victims({0: GB}, free, [helper], now).victims == []


# ── manager with fake GPUs ───────────────────────────────────────────────────

VRAM = {"chat:7b": 10 * GB, "other:7b": 10 * GB, "emb:1": 2 * GB, "big:30b": 14 * GB}


class GPUEngine(ChatEngine):
    """A fake engine that occupies VRAM[name] on its GPUs and has slots."""

    next_pid = 1000
    saved: dict = {}

    def __init__(self, spec):
        super().__init__(spec)
        GPUEngine.next_pid += 1
        self.pid = GPUEngine.next_pid
        self.restored = []
        self.slot_tokens = {0: 0, 1: 0}

    async def slots(self):
        return [{"id": i, "is_processing": False, **({"n_prompt_tokens": n} if n else {})}
                for i, n in self.slot_tokens.items()]

    async def save_slot(self, slot, filename):
        (self.spec.slot_dir / filename).write_bytes(b"x" * self.slot_tokens[slot])
        return {"n_saved": self.slot_tokens[slot], "n_written": self.slot_tokens[slot]}

    async def restore_slot(self, slot, filename):
        data = (self.spec.slot_dir / filename).read_bytes()
        self.restored.append((slot, len(data)))
        self.slot_tokens[slot] = len(data)
        return {"n_restored": len(data)}


def fake_gpus():
    gpus = [{"index": i, "name": "fake", "total": 16 * GB, "used": 0, "util": 0, "temp": 40, "pids": {}}
            for i in (0, 1)]
    for e in ChatEngine.instances:
        if e.alive:
            devs = devices_of(e.spec.device)
            for d in devs:
                share = VRAM.get(e.spec.name, GB) // len(devs)
                gpus[d]["used"] += share
                gpus[d]["pids"][e.pid] = share
    return gpus


@pytest.fixture
def sched(tmp_path, monkeypatch):
    monkeypatch.setattr("sallm_server.admin.gpu_status", fake_gpus)
    ChatEngine.instances.clear()
    ChatEngine.fail = None
    config = tmp_path / "config.yaml"
    config.write_text("# mine\nmodels: {}\n")
    settings = load_settings(config)
    settings.home = settings.cli_overrides["home"] = tmp_path
    settings.scheduler.min_residency = 0
    store = model_store(tmp_path)
    for name in ("chat:7b", "other:7b", "big:30b"):
        add_model(store, name, embedding=False)
    add_model(store, "emb:1")
    manager = ModelManager(settings, store, engine_factory=GPUEngine, gpu_reader=fake_gpus)

    def estimate(model, spec, gpus):  # what the fake engines will really take
        devs = devices_of(spec.device)
        return {d: VRAM.get(spec.name, GB) // len(devs) for d in devs}

    monkeypatch.setattr(manager, "estimate", estimate)
    api = TestClient(create_app(settings, store, manager))
    admin = TestClient(create_admin_app(settings, store, manager))
    with api:
        yield api, admin, settings, manager


def running(manager):
    return sorted(i.model.name.display for i in manager.running())


def test_evicts_before_loading_by_score(sched):
    api, admin, settings, manager = sched
    settings.scheduler.move_to_fit = False
    admin.post("/admin/load", json={"model": "emb:1"})  # GPU1
    api.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    r = admin.post("/admin/load", json={"model": "other:7b"})
    assert r.status_code == 200, r.text
    assert running(manager) == ["emb:1", "other:7b"]  # chat:7b went before the load, emb (GPU1) stayed
    assert len(ChatEngine.instances) == 3  # no failed attempt
    [unload] = manager.stats.recent(kind="unload")
    assert unload["model"] == "chat:7b" and unload["error"] == "evicted for other:7b"
    assert admin.get("/admin/state").json()["recent"]["evictions"] == 1


def test_moves_to_free_gpu_instead_of_evicting(sched):
    api, admin, settings, manager = sched
    admin.post("/admin/load", json={"model": "chat:7b"})
    admin.post("/admin/load", json={"model": "other:7b"})
    assert running(manager) == ["chat:7b", "other:7b"]
    other = manager._loaded["other:7b"]
    assert other.spec.device == "CUDA1" and other.auto_placed
    assert manager.pending_restart(other) is False  # placement is not a settings change
    state = {m["name"]: m for m in admin.get("/admin/state").json()["loaded"]}
    assert state["other:7b"]["auto_placed"] is True


def test_pins_load_and_stay(sched):
    api, admin, settings, manager = sched
    settings.scheduler.move_to_fit = False
    r = admin.post("/admin/set", json={"model": "chat:7b", "key": "pin", "value": "on"}).json()
    assert r["value"] is True and r["applies"] == "now"

    async def until_loaded():
        for _ in range(100):
            if "chat:7b" in running(manager):
                return
            await asyncio.sleep(0.02)

    api.portal.call(until_loaded)
    assert running(manager) == ["chat:7b"]
    assert manager._loaded["chat:7b"].expires_at is None
    # other:7b needs GPU0 too, but the pinned model is never evicted.
    admin.post("/admin/load", json={"model": "other:7b"})
    assert "chat:7b" in running(manager)
    assert admin.post("/admin/unload", json={"model": "chat:7b"}).json()["unloaded"] is True  # by hand: yes
    sch = admin.get("/admin/scheduler").json()
    assert sch["pins"] == ["chat:7b"]
    assert "pin: true" in settings.config_path.read_text()


def test_parks_on_unload_and_restores_on_reload(sched):
    api, admin, settings, manager = sched
    admin.post("/admin/load", json={"model": "chat:7b"})
    engine = manager._loaded["chat:7b"].engine
    engine.slot_tokens = {0: 3037, 1: 0}
    admin.post("/admin/unload", json={"model": "chat:7b"})
    parked = manager.parking.summary("chat:7b")
    assert parked["slots"] == 1 and parked["tokens"] == 3037
    st = admin.get("/admin/state").json()
    [warm] = st["warm"]
    assert warm["name"] == "chat:7b" and warm["parked"]["tokens"] == 3037
    models = {m["name"]: m for m in admin.get("/admin/models").json()["models"]}
    assert models["chat:7b"]["temperature"] == "warm" and models["other:7b"]["temperature"] == "cold"
    # A restarted server finds the parked cache too.
    assert Parking(settings.scheduler.park_dir, settings.home / "parked").summary("chat:7b")["tokens"] == 3037

    api.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]})
    new = manager._loaded["chat:7b"]
    assert new.engine is not engine and new.engine.restored == [(0, 3037)] and new.restored_tokens == 3037
    assert manager.parking.summary("chat:7b") is None  # files gone once restored
    assert not list(new.spec.slot_dir.glob("slot*.bin"))


def test_parked_cache_from_other_settings_is_discarded(sched):
    api, admin, settings, manager = sched
    admin.post("/admin/load", json={"model": "chat:7b"})
    manager._loaded["chat:7b"].engine.slot_tokens = {0: 500, 1: 0}
    admin.post("/admin/unload", json={"model": "chat:7b"})
    admin.post("/admin/set", json={"model": "chat:7b", "key": "ctx_size", "value": "8k"})
    admin.post("/admin/load", json={"model": "chat:7b"})
    assert manager._loaded["chat:7b"].engine.restored == []
    assert manager.parking.summary("chat:7b") is None


def test_parking_moves_to_disk_and_expires(tmp_path):
    p = Parking(tmp_path / "ram", tmp_path / "disk")

    class E:
        def __init__(self, folder, tokens):
            self.folder, self.tokens = folder, tokens

        async def slots(self):
            return [{"id": 0, "n_prompt_tokens": self.tokens}]

        async def save_slot(self, slot, filename):
            (self.folder / filename).write_bytes(b"x" * self.tokens)
            return {"n_saved": self.tokens, "n_written": self.tokens}

    async def go():
        await p.park("a:1", "f1", E(p.slot_dir("a:1", "f1"), 100))
        await p.park("b:1", "f2", E(p.slot_dir("b:1", "f2"), 100))

    asyncio.run(go())
    p.entries["a:1"].slots[0].saved_at -= 10
    p.sweep(cooldown=60, ram_budget=150)
    assert p.entries["a:1"].on_disk and not p.entries["b:1"].on_disk  # oldest moved
    assert (tmp_path / "disk" / "a_1" / "f1" / "slot0.bin").exists()
    p.sweep(cooldown=60, ram_budget=150, now=time.time() + 120)
    assert p.entries == {}


def test_priority_admission(sched):
    """One slot: queued requests enter by class, not arrival."""
    api, admin, settings, manager = sched
    admin.post("/admin/set", json={"model": "chat:7b", "key": "parallel", "value": "1"})

    async def go():
        order = []

        async def req(p):
            async with manager.use("chat:7b", priority=p):
                order.append(p)
                await asyncio.sleep(0.01)

        async with manager.use("chat:7b", priority="batch"):
            tasks = [asyncio.create_task(req(p)) for p in ("batch", "helper", "interactive")]
            await asyncio.sleep(0.05)
            q = admin_state_queue()
            assert q == 3
        await asyncio.gather(*tasks)
        return order

    def admin_state_queue():
        return len(manager.queue("chat:7b"))

    assert api.portal.call(go) == ["interactive", "helper", "batch"]


def test_requests_are_classified_and_logged(sched):
    api, admin, settings, manager = sched
    r = admin.post("/admin/priority", json={"action": "add", "rule": {"client": "pawn-mem*", "priority": "batch"}})
    assert r.status_code == 200 and r.json()["rules"] == [{"index": 1, "client": "pawn-mem*", "priority": "batch"}]
    api.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]},
             headers={"X-Sallm-Client": "pawn-memory"})
    api.post("/api/chat", json={"model": "chat:7b", "messages": [{"role": "user", "content": "x"}]},
             headers={"X-Sallm-Priority": "helper"})
    reqs = admin.get("/admin/requests").json()["requests"]
    assert [(e["priority"], e["client"]) for e in reqs] == [("batch", "pawn-memory"), ("helper", "testclient")]
    assert [e["client"] for e in admin.get("/admin/requests", params={"q": "pawn"}).json()["requests"]] == [
        "pawn-memory"]
    state = admin.get("/admin/state").json()["loaded"][0]
    assert state["priority"] == "helper" and state["queue"] == 0  # highest class served recently
    assert admin.post("/admin/priority", json={"action": "remove", "index": 1}).json()["rules"] == []
    assert admin.post("/admin/priority", json={"action": "remove", "index": 1}).status_code == 400
    assert "# mine" in settings.config_path.read_text()


def test_scheduler_knobs(sched):
    api, admin, settings, manager = sched
    r = admin.post("/admin/scheduler/set", json={"key": "cooldown", "value": "10m"}).json()
    assert r["value"] == "10m" and r["knobs"]["cooldown"] == 600
    assert settings.scheduler.cooldown == 600
    admin.post("/admin/scheduler/set", json={"key": "default_priority", "value": "helper"})
    assert settings.default_priority == "helper"
    for key, value in [("cooldown", "soon"), ("parking", "maybe"), ("nope", 1), ("park_ram_gb", "-1")]:
        assert admin.post("/admin/scheduler/set", json={"key": key, "value": value}).status_code == 400, key
    admin.post("/admin/scheduler/set", json={"key": "cooldown", "value": "default"})
    assert settings.scheduler.cooldown == 1800
    text = settings.config_path.read_text()
    assert "# mine" in text and "default_priority: helper" in text


def test_measured_vram_replaces_estimate(sched):
    api, admin, settings, manager = sched
    manager.estimate = ModelManager.estimate.__get__(manager)  # the real one
    api.portal.call(manager.load, "emb:1")  # on the server's loop, where the measuring task runs

    async def wait():
        for _ in range(100):
            if manager.measured:
                return
            await asyncio.sleep(0.05)

    api.portal.call(wait)
    [(key, used)] = manager.measured.items()
    assert key.startswith("emb:1|") and used == {1: 2 * GB}
    m = manager.store.get("emb:1")
    assert manager.estimate(m, manager.spec(m), fake_gpus()) == {1: 2 * GB}
    from dataclasses import replace
    # Measured on GPU1 carries over to GPU0 (same settings, one card).
    assert manager.estimate(m, replace(manager.spec(m), device="CUDA0"), fake_gpus()) == {0: 2 * GB}
    assert (settings.home / "measured.json").exists()


def test_resident_fraction(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"\1" * (1 << 20))
    frac = resident_fraction(path)
    assert frac is not None and frac > 0.9  # just written: in page cache
    assert resident_fraction(tmp_path / "missing") is None


def test_config_parses_scheduler_and_rules(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("scheduler:\n  cooldown: 5m\n  park_ram_gb: 2\n  parking: off\n"
                   "priority_rules:\n  - {client: 'x*', priority: batch}\n"
                   "default_priority: helper\nmodels:\n  'a:1': {pin: true, priority: batch}\n")
    s = load_settings(cfg)
    assert s.scheduler.cooldown == 300 and s.scheduler.park_ram_bytes == 2 * GB and s.scheduler.parking is False
    assert s.priority_rules[0].client == "x*" and s.default_priority == "helper"
    ms = s.model_settings("a:1", "completion")
    assert ms.pin is True and ms.priority == "batch"
    cfg.write_text("priority_rules:\n  - {client: x, priority: urgent}\n")
    with pytest.raises(ValueError):
        load_settings(cfg)
    assert config_edit.validate("pin", "on") is True and config_edit.validate("priority", "batch") == "batch"
