"""M6 phase 1: memory congestion is recorded with its cause (PLAN.md §8)."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from sallama.admin import create_admin_app
from sallama.api import create_app
from sallama.config import ModelSettings, Settings
from sallama.congestion import CongestionLog, Event, recommend
from sallama.engine import ModelUnavailable, OutOfMemory, load_error
from sallama.manager import SAFETY, ModelManager
from sallama.scheduler import devices_of

from helpers import GB, FakeGpuHost, add_model, model_store

SIZES = {"a:7b": 10 * GB, "b:7b": 10 * GB, "small:1b": 4 * GB, "big:30b": 14 * GB}


@pytest.fixture
def box(tmp_path):
    settings = Settings(home=tmp_path)
    sch = settings.scheduler
    sch.min_residency, sch.parking, sch.affinity, sch.move_to_fit, sch.load_wait = 0, False, False, False, 0.6
    store = model_store(tmp_path)
    for name in SIZES:
        add_model(store, name, embedding=False)
    host = FakeGpuHost(dict(SIZES))
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)

    def estimate(model, spec, gpus):  # right, unless a test says otherwise
        devs = devices_of(spec.device)
        return {d: host.sizes[model.name.display] // len(devs) for d in devs}

    manager.estimate = estimate
    return settings, manager, host


def run(manager, fn):
    async def go():
        try:
            return await fn()
        finally:
            await manager.shutdown()

    return asyncio.run(go())


def reasons(manager) -> list[str]:
    return [e.reason for e in manager.congestion.recent if e.reason != "estimate"]


def only(manager, reason) -> Event:
    [e] = [e for e in manager.congestion.recent if e.reason == reason]
    return e


# ── the race: memory taken between the decision and the load ─────────────────

def test_memory_taken_mid_load_is_recorded_as_oom_retry(box):
    settings, manager, host = box

    async def go():
        await manager.load("a:7b")  # 10 GB on GPU0: 6 GB left, small:1b (4 GB) fits by estimate

        async def grab(spec):  # another process takes 3 GB while small:1b loads
            if spec.name == "small:1b" and not host.external:
                host.external[0] = 3 * GB

        host.before_alloc = grab
        await manager.load("small:1b")
        return sorted(manager._loaded)

    assert run(manager, go) == ["small:1b"]  # a:7b went to make room on the retry
    assert reasons(manager) == ["evicted_for", "oom_retry"]
    e = only(manager, "oom_retry")
    assert e.need == {0: 4 * GB} and e.victims == ["a:7b"] and e.device == "CUDA0"
    assert e.free[0] == 6 * GB - SAFETY  # what the decision saw
    assert e.other == {0: 0, 1: 0}  # nobody else at decision time
    assert e.free_at_failure[0] == 3 * GB  # 3 GB gone by the time it loaded
    assert "out of memory" in e.detail
    assert only(manager, "evicted_for").partner == "small:1b"


def test_stale_reading_then_oom_retry(box):
    """nvidia-smi read before an outside process grew: the same race."""
    settings, manager, host = box

    async def go():
        await manager.load("a:7b")
        host.freeze()  # the reader still says 6 GB free on GPU0
        host.external[0] = 4 * GB
        await manager.load("small:1b")

    run(manager, go)
    e = only(manager, "oom_retry")
    assert e.free[0] == 6 * GB - SAFETY and e.free_at_failure[0] == 6 * GB  # stale both times (raw, no margin)
    assert e.victims == ["a:7b"]


# ── failures ─────────────────────────────────────────────────────────────────

def test_pinned_model_in_the_way_fails_with_oom_failed(box):
    settings, manager, host = box
    settings.models["big:30b"] = ModelSettings(pin=True)

    async def go():
        await manager.load("big:30b")  # 14 GB on GPU0, pinned
        await manager.load("small:1b")

    with pytest.raises(OutOfMemory) as info:
        run(manager, go)
    assert getattr(info.value, "congestion_recorded", False)
    assert reasons(manager) == ["no_room", "oom_failed"]
    no_room = only(manager, "no_room")
    assert no_room.blocked == ["big:30b"] and no_room.victims == []
    assert only(manager, "oom_failed").need == {0: 4 * GB}
    load = manager.stats.recent(kind="load")[-1]
    assert load["model"] == "small:1b" and load["ok"] is False


def test_busy_model_in_the_way_times_out(box):
    settings, manager, host = box

    async def go():
        await manager.load("a:7b")
        async with manager.use("a:7b"):  # busy: cannot be evicted
            await manager.load("b:7b")

    started = time.monotonic()
    with pytest.raises(OutOfMemory):
        run(manager, go)
    assert time.monotonic() - started >= settings.scheduler.load_wait
    assert reasons(manager) == ["no_room", "oom_retry", "load_wait_timeout"]
    assert "waiting for busy models" in only(manager, "oom_retry").detail
    assert only(manager, "no_room").blocked == ["a:7b"]


# ── thrash ───────────────────────────────────────────────────────────────────

def test_two_models_evicting_each_other_is_thrash(box):
    settings, manager, host = box

    async def go():
        for name in ("a:7b", "b:7b", "a:7b", "b:7b"):  # both on GPU0, 10 GB each
            await manager.load(name)

    run(manager, go)
    assert reasons(manager) == ["evicted_for", "evicted_for", "thrash", "evicted_for", "thrash"]
    thrash = [e for e in manager.congestion.recent if e.reason == "thrash"]
    assert [(e.model, e.partner) for e in thrash] == [("a:7b", "b:7b"), ("b:7b", "a:7b")]
    [hint] = [r for r in recommend(list(manager.congestion.recent)) if r["kind"] == "thrash"]
    assert hint["count"] == 2 and "a:7b and b:7b" in hint["text"]


def test_no_thrash_after_the_cooldown(box):
    settings, manager, host = box
    settings.scheduler.cooldown = 0

    async def go():
        for name in ("a:7b", "b:7b", "a:7b"):
            await manager.load(name)

    run(manager, go)
    assert "thrash" not in reasons(manager)


# ── hidden shortage: layers moved to RAM ─────────────────────────────────────

def test_partial_offload_is_recorded(box):
    settings, manager, host = box
    host.fit = True
    host.external[0] = 8 * GB

    async def go():
        await manager.load("a:7b")  # 10 GB, 8 GB free: loads with a fifth of its layers in RAM

    run(manager, go)
    assert reasons(manager) == ["no_room", "partial_offload"]
    assert only(manager, "partial_offload").detail == "32/40 layers on GPU"


def test_partial_offload_of_a_model_larger_than_its_cards_is_not_congestion(box):
    settings, manager, host = box
    host.fit = True
    host.external[0] = 8 * GB
    manager._file_size = lambda path: 30 * GB  # weights larger than the card: spills by design

    run(manager, lambda: manager.load("a:7b"))
    assert "partial_offload" not in reasons(manager)


def test_offload_parsed_from_llama_server_log(tmp_path):
    from sallama.config import EngineSettings
    from sallama.engine import LlamaServer, ModelSpec

    engine = LlamaServer(ModelSpec(name="m:1", kind="completion", weights=tmp_path / "w", ctx_size=4096), EngineSettings(), tmp_path)
    engine.log_path.write_text("old run\nload_tensors: offloaded 49/49 layers to GPU\n")
    engine._log_start = engine.log_path.stat().st_size
    assert engine.offload() is None  # nothing said since this start
    with open(engine.log_path, "a") as f:
        f.write("llama_params_fit: fitting\nload_tensors: offloaded 31/49 layers to GPU\n")
    assert engine.offload() == (31, 49)
    assert isinstance(load_error("m:1", 1, "cudaMalloc failed: out of memory"), OutOfMemory)


# ── estimate vs measured ─────────────────────────────────────────────────────

def test_estimate_error_is_recorded(box):
    settings, manager, host = box
    manager.estimate = lambda model, spec, gpus: {0: 6 * GB}  # 4 GB low

    async def go():
        await manager.load("a:7b")
        await asyncio.sleep(1.3)  # the measurement runs a second after the load

    run(manager, go)
    e = only(manager, "estimate")
    assert e.need == {0: 6 * GB} and e.measured == {0: 10 * GB}
    assert manager.congestion.estimate_error[("a:7b", 0)] == 4 * GB


# ── the log ──────────────────────────────────────────────────────────────────

def test_log_survives_restart_and_prunes_old_days(tmp_path):
    folder = tmp_path / "congestion"
    log = CongestionLog(folder, keep_days=2)
    log.add("a:7b", "oom_failed", need={0: GB}, client="pawn")
    log.add("a:7b", "evicted_for", partner="b:7b")
    old = folder / "congestion-20000101.jsonl"
    old.write_text(json.dumps({"at": 1, "model": "x", "reason": "thrash"}) + "\n")
    log.prune()
    assert not old.exists()

    again = CongestionLog(folder)
    events = again.history(time.time() - 60)
    assert [e.reason for e in events] == ["oom_failed", "evicted_for"]
    assert events[0].need == {0: GB} and events[0].client == "pawn"
    s = again.summary(time.time() - 60)
    [m] = s["models"]
    assert m["model"] == "a:7b" and m["failures"] == 1 and m["clients"] == {"pawn": 1}
    assert m["counts"] == {"oom_failed": 1, "evicted_for": 1} and m["partners"] == {"b:7b": 1}
    assert again.history(time.time() + 60) == []


def test_recommendations_name_the_cause():
    now = time.time()
    ev = [Event(now, "small:1b", "oom_retry", client="pawn", need={0: 4 * GB}, free={0: 6 * GB},
                free_at_failure={0: 3 * GB}) for _ in range(3)]
    ev.append(Event(now, "small:1b", "oom_failed", client="pawn", other={0: 2 * GB}))
    ev.append(Event(now, "stt/x", "work_oom"))
    [oom, work] = recommend(ev)
    assert oom["kind"] == "oom" and oom["count"] == 4 and "client pawn" in oom["text"]
    assert "fell by up to 3.0 GB" in oom["text"] and "1 load(s) failed" in oom["text"]
    assert work["kind"] == "work_oom"


# ── metrics and the admin API ────────────────────────────────────────────────

def test_admin_and_metrics(box):
    settings, manager, host = box
    manager.congestion.add("a:7b", "oom_failed", client="pawn")
    manager.congestion.add("a:7b", "estimate", need={0: 6 * GB}, measured={0: 10 * GB})
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    data = admin.get("/admin/congestion", params={"since": 600}).json()
    assert data["window"] == 600 and data["models"][0]["failures"] == 1
    assert data["models"][0]["estimate_error"] == {"0": 4 * GB}
    assert [e["reason"] for e in data["recent"]] == ["oom_failed"]
    assert {"model": "a:7b", "reason": "oom_failed", "count": 1} in data["totals_since_start"]
    assert admin.get("/admin/scheduler").json()["knobs"]["congestion_log_days"] == 14
    with TestClient(create_app(settings, manager.store, manager)) as api:
        text = api.get("/metrics").text
    assert 'sallama_congestion_total{model="a:7b",reason="oom_failed"} 1' in text
    assert 'sallama_estimate_error_bytes{model="a:7b",gpu="0"} 4000000000' in text
    assert "reason=\"estimate\"" not in text


# ── phase 2: speech working memory is reserved ───────────────────────────────

def _busy_worker(manager, host):
    """small:1b stands in for a speech worker on GPU0 (4 GB idle)."""
    loaded = manager._loaded["small:1b"]
    loaded.base_vram = {0: 4 * GB}
    return loaded


@pytest.mark.parametrize("reserve", [True, False])
def test_reserved_work_steers_a_load_away(box, reserve):
    settings, manager, host = box
    settings.scheduler.move_to_fit = True

    async def go():
        await manager.load("small:1b")
        worker = _busy_worker(manager, host)
        async with manager.use("small:1b"):  # a long transcription running
            with manager.reserve_work(worker, 6 * GB if reserve else None):
                await manager.load("b:7b")  # 10 GB; GPU0 shows 12 GB free
                placed = manager._loaded["b:7b"].spec.device
                try:
                    host.grow(worker.engine.pid, 0, 6 * GB)  # the transcription reaches its peak
                    grew = True
                except OutOfMemory:
                    grew = False
        return placed, grew

    placed, grew = run(manager, go)
    if reserve:
        assert placed == "CUDA1" and grew  # kept off the GPU the work needs
        assert manager._decision["b:7b"]["reserved"] == {0: 6 * GB}
    else:
        assert placed == "CUDA0" and not grew  # the old behaviour: the work runs out of memory


def test_outstanding_work_shrinks_as_the_worker_grows(box):
    settings, manager, host = box

    async def go():
        await manager.load("small:1b")
        worker = _busy_worker(manager, host)
        with manager.reserve_work(worker, 6 * GB):
            assert manager.outstanding_work(host.read()) == {0: 6 * GB}
            host.grow(worker.engine.pid, 0, 4 * GB)
            assert manager.outstanding_work(host.read()) == {0: 2 * GB}
            host.grow(worker.engine.pid, 0, 3 * GB)  # beyond the reservation
            assert manager.outstanding_work(host.read()) == {}
            free, reserved = manager.free_for_decision(host.read())
            assert reserved == {} and free[0] == 16 * GB - 11 * GB - SAFETY
            worker.base_vram = {}  # idle size unknown: the whole reservation counts
            assert manager.outstanding_work(host.read()) == {0: 6 * GB}
        assert manager.outstanding_work(host.read()) == {}
        cpu = manager._loaded["small:1b"]
        cpu.spec.device = "cpu"
        with manager.reserve_work(cpu, 6 * GB):  # on the CPU: no GPU memory reserved
            assert cpu.work_reserved == {}

    run(manager, go)


# ── phase 2: the safety margin adapts ────────────────────────────────────────

def _estimates(manager, errors, gpu=0, detail=""):
    for err in errors:
        manager.congestion.add("m", "estimate", need={gpu: 4 * GB}, measured={gpu: 4 * GB + err}, detail=detail)


def test_safety_margin_follows_estimate_errors(box):
    settings, manager, host = box
    assert manager.safety(0) == SAFETY  # nothing learnt
    _estimates(manager, [GB])
    assert manager.safety(0) == GB and manager.safety(1) == SAFETY  # per GPU
    _estimates(manager, [5 * GB])
    assert manager.safety(0) == settings.scheduler.safety_max_bytes  # capped
    _estimates(manager, [0] * 18)  # estimates hold again: the outliers fall out of the 90th percentile
    assert manager.safety(0) == SAFETY
    _estimates(manager, [-GB] * 5)  # too high is not a reason to keep more free
    assert manager.safety(0) == SAFETY
    _estimates(manager, [8 * GB] * 20, gpu=1, detail="spills to RAM by design")
    assert manager.safety(1) == SAFETY  # by design, not an error
    _estimates(manager, [GB] * 3)
    settings.scheduler.safety_adaptive = False
    assert manager.safety(0) == SAFETY


def test_safety_margin_changes_the_decision(box):
    settings, manager, host = box

    async def go():
        await manager.load("a:7b")  # 10 GB on GPU0: 6 GB left
        await manager.load("small:1b")  # 4 GB fits with the 256 MB margin
        await manager.unload("small:1b")
        settings.scheduler.safety_max_bytes = 3 * GB
        _estimates(manager, [5 * GB // 2] * 3)  # estimates were 2.5 GB low lately
        await manager.load("small:1b")  # 6 GB - 2.5 GB margin < 4 GB: makes room first
        return sorted(manager._loaded)

    assert run(manager, go) == ["small:1b"]
    assert "oom_retry" not in reasons(manager)  # by estimate, before the engine failed
    assert only(manager, "evicted_for").model == "a:7b"


def test_safety_margin_survives_a_restart(box):
    settings, manager, host = box
    _estimates(manager, [GB] * 3)
    again = ModelManager(settings, manager.store, engine_factory=host.engine, gpu_reader=host.read)
    assert again.safety(0) == GB


def test_phase2_knobs_and_metrics(box):
    settings, manager, host = box
    settings.config_path = settings.home / "config.yaml"
    _estimates(manager, [GB] * 3)
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    r = admin.post("/admin/scheduler/set", json={"key": "safety_max_gb", "value": "0.5"})
    assert r.status_code == 200 and r.json()["knobs"]["safety_max_gb"] == 0.5
    assert manager.safety(0) == 5 * 10**8
    data = admin.get("/admin/congestion").json()
    assert data["safety"] == {"0": 5 * 10**8, "1": SAFETY} and data["reserved"] == {}
    admin.post("/admin/scheduler/set", json={"key": "safety_adaptive", "value": "off"})
    assert manager.safety(0) == SAFETY
    with TestClient(create_app(settings, manager.store, manager)) as api:
        text = api.get("/metrics").text
    assert f'sallama_safety_margin_bytes{{gpu="0"}} {SAFETY}' in text
    assert "sallama_speech_work_reserved_bytes" in text


# ── phase 3: circuit breaker, ladder, 503 ────────────────────────────────────

def _pin_big(settings):
    settings.models["big:30b"] = ModelSettings(pin=True)  # 14 GB on GPU0, never evicted


def _fail_small(manager, n, priority="batch"):
    """n requests for small:1b, each failing to load next to the pinned model."""
    async def go():
        if "big:30b" not in manager._loaded:
            await manager.load("big:30b")
        out = []
        for _ in range(n):
            try:
                async with manager.use("small:1b", priority=priority):
                    out.append("ok")
            except ModelUnavailable as exc:
                out.append(exc.reason)
        return out

    return go


def attempts(host, name="small:1b"):
    return sum(1 for e in host.engines if e.spec.name == name)


def test_breaker_opens_after_failed_loads_and_refuses(box):
    settings, manager, host = box
    _pin_big(settings)
    out = run(manager, _fail_small(manager, 5))
    assert out == ["oom_failed"] * 3 + ["breaker_open"] * 2
    assert attempts(host) == 3  # refused requests touch no memory
    b = manager.breakers["small:1b"]
    assert b.state == "open" and b.trips == 1 and len(b.failures) == 3  # refusals not counted
    assert 55 < b.until - time.time() <= 60
    assert reasons(manager).count("refused") == 2
    assert [e.detail.split(" (")[0] for e in manager.congestion.recent if e.reason == "breaker"] == ["open for 60 s"]


def test_breaker_off_with_threshold_zero(box):
    settings, manager, host = box
    _pin_big(settings)
    settings.scheduler.breaker_threshold = 0
    assert run(manager, _fail_small(manager, 4)) == ["oom_failed"] * 4
    assert manager.breakers == {}


def test_higher_class_goes_through_an_open_breaker_as_a_probe(box):
    settings, manager, host = box
    _pin_big(settings)

    async def go():
        await _fail_small(manager, 3, "batch")()
        return await _fail_small(manager, 1, "helper")()

    assert run(manager, go) == ["oom_failed"]  # helper outranks the batch failures: tried, failed
    b = manager.breakers["small:1b"]
    assert b.trips == 2 and b.top == "helper"  # opened again, twice as long
    assert 115 < b.until - time.time() <= 120
    assert attempts(host) == 4


def test_half_open_probe_closes_on_success_and_reopens_on_failure(box):
    settings, manager, host = box
    _pin_big(settings)

    async def go():
        await _fail_small(manager, 3)()
        b = manager.breakers["small:1b"]
        b.until = time.time() - 1  # cool-down over: half-open
        assert b.as_dict(time.time())["state"] == "half_open"
        b.probing = True  # a probe already running: others are refused
        assert await _fail_small(manager, 1)() == ["breaker_open"]
        b.probing = False
        assert await _fail_small(manager, 1)() == ["oom_failed"]  # the probe fails
        assert b.trips == 2 and not b.probing and 115 < b.until - time.time() <= 120
        b.until = time.time() - 1
        settings.models["big:30b"] = ModelSettings(pin=False)
        await manager.unload("big:30b")
        return await _fail_small(manager, 1)()  # the probe loads: closed

    assert run(manager, go) == ["ok"]
    assert manager.breakers == {}
    details = [e.detail for e in manager.congestion.recent if e.reason == "breaker"]
    assert details[-1] == "closed after 2 trip(s)" and details.count("half-open: probing") == 2


def test_normal_evictions_never_trip_the_breaker(box):
    settings, manager, host = box

    async def go():
        for name in ("a:7b", "b:7b") * 4:
            await manager.load(name)

    run(manager, go)
    assert manager.breakers == {} and "thrash" in reasons(manager)


def test_operator_load_and_reset_close_the_breaker(box):
    settings, manager, host = box
    _pin_big(settings)
    run(manager, _fail_small(manager, 3))
    assert manager.reset_breaker("small:1b") == ["small:1b"] and manager.breakers == {}
    run(manager, _fail_small(manager, 3))
    settings.models["big:30b"] = ModelSettings(pin=False)
    run(manager, lambda: manager.load("small:1b", force=True))  # past the open breaker
    assert manager.breakers == {}


# ── ladder: step down early instead of waiting ───────────────────────────────

def _register(manager, result, calls):
    async def step(model, priority, placement, reason):
        calls.append((model.name.display, reason))
        return result

    manager.fallbacks["substitute"] = step
    manager.step_applies["substitute"] = lambda model: True


def test_steps_down_at_once_when_a_pinned_model_is_in_the_way(box):
    settings, manager, host = box
    _pin_big(settings)
    calls = []
    _register(manager, ("big:30b", None), calls)

    async def go():
        await manager.load("big:30b")
        async with manager.use("small:1b") as lease:
            return lease.loaded.key, lease.routed_from

    assert run(manager, go) == ("big:30b", "small:1b")
    assert calls == [("small:1b", "no_room")]
    assert attempts(host) == 0  # never tried to load small:1b
    assert only(manager, "no_room").detail == "stepping down the ladder"


def test_busy_model_in_the_way_waits_only_substitute_after(box):
    settings, manager, host = box
    settings.scheduler.substitute_after, settings.scheduler.load_wait = 0.3, 30
    calls = []
    _register(manager, ("a:7b", None), calls)

    async def go():
        await manager.load("a:7b")
        async with manager.use("a:7b"):  # busy
            started = time.monotonic()
            async with manager.use("b:7b") as lease:
                return lease.loaded.key, time.monotonic() - started

    key, waited = run(manager, go)
    assert key == "a:7b" and 0.3 <= waited < 2  # not load_wait (30 s)
    assert calls == [("b:7b", "load_wait")]
    assert "load_wait_timeout" not in reasons(manager) and manager.breakers == {}


def test_no_step_applies_full_try_then_503(box):
    settings, manager, host = box
    settings.scheduler.substitute_after, settings.scheduler.load_wait = 0.2, 0.6
    calls = []
    _register(manager, None, calls)

    async def go():
        await manager.load("a:7b")
        async with manager.use("a:7b"):
            async with manager.use("b:7b"):
                pass

    with pytest.raises(ModelUnavailable) as info:
        run(manager, go)
    assert info.value.reason == "load_wait_timeout" and info.value.retry_after >= 1
    assert calls == [("b:7b", "load_wait")]


def test_failed_load_is_not_tried_twice(box):
    settings, manager, host = box
    _pin_big(settings)
    _register(manager, None, [])
    assert run(manager, _fail_small(manager, 1)) == ["oom_failed"]
    assert attempts(host) == 1  # early step-down found nothing, one full try, then 503


def test_model_ladder_without_steps_behaves_as_before(box):
    settings, manager, host = box
    _pin_big(settings)
    calls = []
    _register(manager, ("big:30b", None), calls)
    settings.models["small:1b"] = ModelSettings(on_congestion=["refuse"])
    assert run(manager, _fail_small(manager, 1)) == ["oom_failed"]
    assert calls == []


# ── HTTP and knobs ───────────────────────────────────────────────────────────

def test_open_breaker_is_503_with_retry_after(box):
    settings, manager, host = box
    b = manager.breaker("small:1b")
    b.state, b.until, b.top, b.trips = "open", time.time() + 42, "speech", 1
    msg = [{"role": "user", "content": "hi"}]
    with TestClient(create_app(settings, manager.store, manager)) as api:
        r = api.post("/api/chat", json={"model": "small:1b", "messages": msg, "stream": False})
        assert r.status_code == 503 and r.headers["Retry-After"] in ("41", "42")
        assert r.json()["code"] == "model_unavailable" and "breaker open" in r.json()["error"]
        r = api.post("/v1/chat/completions", json={"model": "small:1b", "messages": msg})
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
        assert r.json()["error"]["type"] == "server_error"
        text = api.get("/metrics").text
    assert 'sallama_breaker_state{model="small:1b",state="open"} 1' in text


def test_ladder_knobs(box):
    from sallama.config import parse_ladder

    settings, manager, host = box
    assert parse_ladder("cpu") == ["cpu", "refuse"]
    assert parse_ladder(["refuse", "substitute", "substitute"]) == ["substitute", "refuse"]
    with pytest.raises(ValueError):
        parse_ladder("pray")
    settings.config_path = settings.home / "config.yaml"
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    r = admin.post("/admin/scheduler/set", json={"key": "on_congestion", "value": "cpu"})
    assert r.status_code == 200 and r.json()["knobs"]["on_congestion"] == "cpu,refuse"
    assert settings.scheduler.on_congestion == ["cpu", "refuse"]
    assert admin.post("/admin/scheduler/set", json={"key": "on_congestion", "value": "pray"}).status_code == 400
    for key, value, want in (("substitute_after", "2s", 2), ("breaker_threshold", "5", 5),
                             ("breaker_window", "5m", 300), ("breaker_cooldown", "2m", 120)):
        assert admin.post("/admin/scheduler/set", json={"key": key, "value": value}).json()["knobs"][key] == want
    r = admin.post("/admin/set", json={"model": "small:1b", "key": "on_congestion", "value": "refuse"})
    assert r.status_code == 200, r.text
    assert manager.ladder(manager.store.get("small:1b")) == ["refuse"]
    assert manager.ladder(manager.store.get("a:7b")) == ["cpu", "refuse"]
    manager.breaker("a:7b").state = "open"
    data = admin.get("/admin/congestion").json()
    assert data["breakers"][0]["model"] == "a:7b" and data["ladder_steps"] == ["refuse", "cpu", "substitute"]
    assert admin.post("/admin/congestion/reset", json={}).json()["closed"] == ["a:7b"]


# ── phase 4: substitution ────────────────────────────────────────────────────

TOOLS = "{% if tools %}...{% endif %}"


@pytest.fixture
def subbox(tmp_path):
    """big:30b pinned on GPU0 (14 GB) keeps want:8b (6 GB) out; GPU1 holds
    loaded models that might serve it instead."""
    settings = Settings(home=tmp_path)
    sch = settings.scheduler
    sch.min_residency, sch.parking, sch.affinity, sch.move_to_fit, sch.load_wait = 0, False, False, False, 0.6
    store = model_store(tmp_path)
    add_model(store, "big:30b", embedding=False)
    add_model(store, "want:8b", embedding=False, chat_template=TOOLS, pad=4000)
    add_model(store, "near:4b", embedding=False, chat_template=TOOLS, pad=2000)
    add_model(store, "tiny:1b", embedding=False, ctx=2048, pad=1000)  # small window, no tools
    add_model(store, "other:4b", embedding=False, chat_template=TOOLS, arch="llama", pad=2000)
    add_model(store, "huge:9b", embedding=False, chat_template=TOOLS, pad=8000)  # larger than want
    for name, dim in (("emb:a", 1024), ("emb:b", 1024), ("emb:c", 768)):
        add_model(store, name, dim=dim)
    host = FakeGpuHost({"big:30b": 14 * GB, "want:8b": 6 * GB, "near:4b": 3 * GB, "tiny:1b": GB,
                        "other:4b": 3 * GB, "huge:9b": 5 * GB, "emb:a": 3 * GB, "emb:b": GB, "emb:c": GB})
    settings.models["big:30b"] = ModelSettings(pin=True)
    settings.models["emb:a"] = ModelSettings(device="CUDA0")
    for name in ("near:4b", "tiny:1b", "other:4b", "huge:9b", "emb:b", "emb:c"):
        settings.models[name] = ModelSettings(device="CUDA1")
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)

    def estimate(model, spec, gpus):
        devs = devices_of(spec.device)
        return {d: host.sizes[model.name.display] // len(devs) for d in devs}

    manager.estimate = estimate
    return settings, manager, host


def _serve(manager, name="want:8b", loaded=("near:4b", "tiny:1b", "other:4b", "huge:9b"), **needs):
    from sallama.scheduler import RequestInfo, current_request

    no_sub = needs.pop("no_substitute", False)

    async def go():
        for n in ("big:30b", *loaded):
            await manager.load(n)
        current_request.set(RequestInfo(needs={"prompt_tokens": 100, **needs}, no_substitute=no_sub))
        try:
            async with manager.use(name) as lease:
                return lease.loaded.key, lease.routed_from
        except ModelUnavailable as exc:
            return "503", exc.reason

    return run(manager, go)


def _want(settings, subs):
    settings.models["want:8b"] = ModelSettings(substitutes=subs)


def test_auto_picks_the_largest_loaded_model_of_the_same_architecture(subbox):
    settings, manager, host = subbox
    _want(settings, ["auto"])
    assert manager.substitute_candidates(manager.store.get("want:8b")) == []  # nothing loaded yet
    assert _serve(manager) == ("near:4b", "want:8b")  # not huge (larger), not other (llama)
    e = only(manager, "substituted")
    assert e.model == "want:8b" and e.partner == "near:4b" and e.detail == "no_room"
    assert attempts(host, "want:8b") == 0  # stepped down before trying


def test_substitute_needs_the_window_vision_and_tools(subbox):
    settings, manager, host = subbox
    _want(settings, ["tiny:1b", "near:4b"])  # listed order wins
    assert _serve(manager) == ("tiny:1b", "want:8b")
    assert _serve(manager, prompt_tokens=5000) == ("near:4b", "want:8b")  # tiny's slot holds 1024
    assert _serve(manager, tools=True) == ("near:4b", "want:8b")  # tiny's template has no tools
    assert _serve(manager, vision=True) == ("503", "oom_failed")  # nobody has a projector


def test_substitute_with_vision(subbox, tmp_path):
    settings, manager, host = subbox
    _want(settings, ["tiny:1b", "near:4b"])

    async def go():
        for n in ("big:30b", "near:4b", "tiny:1b"):
            await manager.load(n)
        manager._loaded["near:4b"].spec.projector = tmp_path / "mmproj.gguf"
        return manager.substitute_candidates(manager.store.get("want:8b"), {"vision": True})

    assert run(manager, go) == ["near:4b"]


def test_substitution_is_opt_in_and_clients_can_refuse_it(subbox):
    settings, manager, host = subbox
    assert _serve(manager) == ("503", "oom_failed")  # no substitutes set: no early step-down either
    assert "substituted" not in reasons(manager) and attempts(host, "want:8b") == 1
    assert not any(e.detail == "stepping down the ladder" for e in manager.congestion.recent)
    _want(settings, ["auto"])
    assert _serve(manager, no_substitute=True) == ("503", "oom_failed")
    _want(settings, ["auto"])
    settings.models["want:8b"].on_congestion = ["refuse"]  # its ladder has no substitute step
    assert _serve(manager) == ("503", "oom_failed")


def test_listed_model_not_loaded_is_skipped(subbox):
    settings, manager, host = subbox
    _want(settings, ["huge:9b", "nope:1b", "near:4b"])
    assert _serve(manager, loaded=("near:4b",)) == ("near:4b", "want:8b")  # huge not loaded: no load for it


def test_embeddings_need_a_listed_model_of_the_same_size(subbox):
    settings, manager, host = subbox
    _want(settings, None)
    loaded = ("emb:b", "emb:c")
    no_cpu = dict(device="CUDA0", cpu_fallback=False)  # substitution alone, not the CPU step
    settings.models["emb:a"] = ModelSettings(substitutes=["auto"], **no_cpu)
    assert _serve(manager, "emb:a", loaded) == ("503", "oom_failed")  # never auto for embeddings
    settings.models["emb:a"] = ModelSettings(substitutes=["emb:c"], **no_cpu)
    assert _serve(manager, "emb:a", loaded) == ("503", "oom_failed")  # 768 vs 1024: another space
    settings.models["emb:a"] = ModelSettings(substitutes=["emb:c", "emb:b"], **no_cpu)
    assert _serve(manager, "emb:a", loaded) == ("emb:b", "emb:a")


def test_substituted_http_responses(subbox):
    settings, manager, host = subbox
    _want(settings, ["auto"])
    msg = [{"role": "user", "content": "hi"}]
    with TestClient(create_app(settings, manager.store, manager)) as api:
        api.portal.call(manager.load, "big:30b")
        api.portal.call(manager.load, "near:4b")
        r = api.post("/v1/chat/completions", json={"model": "want:8b", "messages": msg})
        assert r.status_code == 200, r.text
        assert r.headers["X-Sallama-Routed-From"] == "want:8b" and r.headers["X-Sallama-Served-By"] == "near:4b"
        assert r.json()["model"] == "want:8b"  # strict clients see the name they asked for
        settings.scheduler.substitute_report = "model"
        assert api.post("/v1/chat/completions", json={"model": "want:8b", "messages": msg}).json()["model"] == \
            "near:4b"
        r = api.post("/v1/chat/completions", json={"model": "want:8b", "messages": msg},
                     headers={"X-Sallama-No-Substitute": "1"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
        r = api.post("/v1/chat/completions", json={"model": "near:4b", "messages": msg})
        assert "X-Sallama-Routed-From" not in r.headers  # asked for what served it
        settings.models["emb:a"] = ModelSettings(device="CUDA0", substitutes=["emb:b"])
        api.portal.call(manager.load, "emb:b")
        r = api.post("/api/embed", json={"model": "emb:a", "input": "x"})
        assert r.status_code == 200 and r.headers["X-Sallama-Served-By"] == "emb:b"
        assert r.json()["model"] == "emb:a"
        r = api.post("/v1/embeddings", json={"model": "emb:a", "input": "x"})
        assert r.status_code == 200 and r.headers["X-Sallama-Served-By"] == "emb:b"


def test_substitute_knobs(subbox):
    from sallama.config import parse_substitutes

    settings, manager, host = subbox
    assert parse_substitutes("auto") == ["auto"] and parse_substitutes("off") == []
    assert parse_substitutes("a:1, b:2,a:1") == ["a:1", "b:2"]
    with pytest.raises(ValueError):
        parse_substitutes("auto,a:1")
    settings.config_path = settings.home / "config.yaml"
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    r = admin.post("/admin/set", json={"model": "want:8b", "key": "substitutes", "value": "near:4b,tiny:1b"})
    assert r.status_code == 200, r.text
    assert manager.model_settings(manager.store.get("want:8b")).substitutes == ["near:4b", "tiny:1b"]
    admin.post("/admin/set", json={"model": "want:8b", "key": "substitutes", "value": "off"})
    assert manager.model_settings(manager.store.get("want:8b")).substitutes == []
    r = admin.post("/admin/scheduler/set", json={"key": "substitute_report", "value": "model"})
    assert r.status_code == 200 and settings.scheduler.substitute_report == "model"
    assert admin.post("/admin/scheduler/set", json={"key": "substitute_report", "value": "x"}).status_code == 400


# ── phase 5: the CPU step and auto-demote ────────────────────────────────────

def test_cpu_engine_opens_no_cuda_context(tmp_path):
    from sallama.engine import ModelSpec, build_argv, device_env

    env, device = device_env("cpu")
    assert env["CUDA_VISIBLE_DEVICES"] == "" and device == "none"
    argv = build_argv(ModelSpec(name="m:1", kind="completion", weights=tmp_path / "w", ctx_size=4096,
                                device="cpu"), "llama-server", 1234)
    assert argv[argv.index("--device") + 1] == "none"
    assert devices_of("cpu") == [] and devices_of("CUDA1") == [1]


def test_cpu_instance_holds_no_gpu_memory_by_estimate(box):
    settings, manager, host = box
    manager.estimate = ModelManager.estimate.__get__(manager)  # the real one
    model = manager.store.get("small:1b")
    from dataclasses import replace
    assert manager.estimate(model, replace(manager.spec(model), device="cpu"), host.read()) == {}


def _config(settings, extra=""):
    """A config file matching the box (demote writes and reloads it)."""
    from sallama.config import load_settings

    settings.config_path = settings.home / "config.yaml"
    settings.config_path.write_text(
        "scheduler:\n  min_residency: 0\n  parking: false\n  affinity: false\n  move_to_fit: false\n"
        "  load_wait: 0.6\n  auto_demote_threshold: 3\n" + extra +
        "models:\n  small:1b:\n    cpu_fallback: true\n")
    settings.apply(load_settings(settings.config_path))


def _small_on_cpu(box_, ram=100 * GB):
    settings, manager, host = box_
    _pin_big(settings)
    settings.models["small:1b"] = ModelSettings(cpu_fallback=True)
    manager._ram_reader = lambda: {"total": 128 * GB, "available": ram}


def test_cpu_step_serves_when_no_gpu_has_room(box):
    settings, manager, host = box
    _small_on_cpu(box)

    async def go():
        await manager.load("big:30b")
        used = host.used(0), host.used(1)
        async with manager.use("small:1b") as lease:
            return lease.loaded.key, lease.routed_from, lease.loaded.spec.device, used, (host.used(0), host.used(1))

    key, routed, device, before, during = run(manager, go)
    assert (key, routed, device) == ("small:1b@cpu", "small:1b", "cpu")
    assert before == during  # no GPU memory taken
    e = only(manager, "cpu_fallback")
    assert e.partner == "small:1b@cpu" and e.detail == "no_room"
    assert attempts(host, "small:1b") == 0 and attempts(host, "small:1b@cpu") == 1


def test_cpu_step_needs_permission_ram_and_size(box):
    settings, manager, host = box
    _pin_big(settings)
    manager._ram_reader = lambda: {"available": 100 * GB}
    assert run(manager, _fail_small(manager, 1)) == ["oom_failed"]  # a chat model: not by default
    assert "cpu_fallback" not in reasons(manager)
    settings.scheduler.cpu_kinds = ["embedding", "completion"]
    settings.scheduler.cpu_max_bytes = 1  # larger than allowed
    assert run(manager, _fail_small(manager, 1)) == ["oom_failed"]
    settings.scheduler.cpu_max_bytes = 2 * GB
    manager._ram_reader = lambda: {"available": 10}  # not enough RAM
    assert run(manager, _fail_small(manager, 1)) == ["oom_failed"]
    manager._ram_reader = lambda: {"available": 100 * GB}
    manager.reset_breaker()  # three failures above opened it
    assert run(manager, _fail_small(manager, 1)) == ["ok"]


def test_ladder_order_between_substitute_and_cpu(box):
    settings, manager, host = box
    _small_on_cpu(box)
    settings.models["small:1b"] = ModelSettings(cpu_fallback=True, substitutes=["big:30b"])

    def served():
        async def go():
            await manager.load("big:30b")
            async with manager.use("small:1b") as lease:
                return lease.loaded.key
        return run(manager, go)

    assert served() == "big:30b"  # substitute comes first by default
    settings.models["small:1b"].on_congestion = ["cpu", "substitute"]
    assert served() == "small:1b@cpu"


def test_cpu_step_over_http(box):
    settings, manager, host = box
    _small_on_cpu(box)
    with TestClient(create_app(settings, manager.store, manager)) as api:
        api.portal.call(manager.load, "big:30b")
        r = api.post("/v1/chat/completions", json={"model": "small:1b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.headers["X-Sallama-Served-By"] == "small:1b@cpu"


def test_demote_is_suggested_after_enough_congestion(box):
    settings, manager, host = box
    _small_on_cpu(box)
    settings.scheduler.auto_demote_threshold = 3
    for _ in range(3):
        manager.congestion_event("small:1b", "oom_retry")
        manager.congestion_event("a:7b", "oom_retry")  # a chat model, not allowed on the CPU
    manager.congestion_event("small:1b", "evicted_for")  # does not count
    [s] = manager.demote_suggestions()
    assert s["model"] == "small:1b" and s["count"] == 3 and s["action"]["endpoint"] == "/admin/congestion/apply"
    assert manager._loaded == {} and settings.models["small:1b"].device is None  # suggest changes nothing
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    assert admin.get("/admin/congestion").json()["recommendations"][0]["kind"] == "demote"
    settings.scheduler.auto_demote = "off"
    assert manager.demote_suggestions() == []


def test_applying_a_demote_moves_the_model_to_the_cpu(box):
    settings, manager, host = box
    _config(settings)
    admin_app = create_admin_app(settings, manager.store, manager)
    with TestClient(create_app(settings, manager.store, manager)) as api, TestClient(admin_app) as admin:
        api.portal.call(manager.load, "small:1b")  # on GPU0 for now
        assert manager._loaded["small:1b"].spec.device == "CUDA0"
        r = admin.post("/admin/congestion/apply", json={"model": "small:1b"})
        assert r.status_code == 200, r.text
        assert r.json() == {"model": "small:1b", "device": "cpu", "pin": True, "unloaded": ["small:1b"]}

        async def until_loaded():
            for _ in range(100):
                item = manager._loaded.get("small:1b")
                if item is not None and item.spec.device == "cpu":
                    return item
                await asyncio.sleep(0.02)

        item = admin.portal.call(until_loaded)
        assert item is not None and manager.is_pinned(item)
        assert host.used(0) == host.used(1) == 0  # on the CPU: no GPU memory at all
    text = settings.config_path.read_text()
    assert "device: cpu" in text and "pin: true" in text
    assert only(manager, "demoted_cpu").detail == "by admin: device cpu, pin on"


def test_auto_demote_apply(box):
    settings, manager, host = box
    _config(settings, "  auto_demote: apply\n")
    manager._ram_reader = lambda: {"available": 100 * GB}

    async def go():
        for _ in range(3):
            manager.congestion_event("small:1b", "oom_retry")
        for _ in range(100):
            item = manager._loaded.get("small:1b")
            if item is not None and item.spec.device == "cpu":
                return True
            await asyncio.sleep(0.02)

    assert run(manager, go)
    assert settings.models["small:1b"].device == "cpu" and settings.models["small:1b"].pin
    assert only(manager, "demoted_cpu").detail.startswith("by auto")


def test_phase5_knobs(box):
    settings, manager, host = box
    _config(settings)
    admin = TestClient(create_admin_app(settings, manager.store, manager))
    for key, value, want in (("cpu_kinds", "embedding,completion", "embedding,completion"),
                             ("cpu_max_gb", "4", 4.0), ("auto_demote", "apply", "apply"),
                             ("auto_demote_threshold", "7", 7)):
        r = admin.post("/admin/scheduler/set", json={"key": key, "value": value})
        assert r.status_code == 200 and r.json()["knobs"][key] == want, (key, r.text)
    assert settings.scheduler.cpu_kinds == ["embedding", "completion"]
    for key, value in (("cpu_kinds", "speech"), ("auto_demote", "maybe")):
        assert admin.post("/admin/scheduler/set", json={"key": key, "value": value}).status_code == 400
    r = admin.post("/admin/set", json={"model": "a:7b", "key": "device", "value": "cpu"})
    assert r.status_code == 200 and settings.models["a:7b"].device == "cpu"
    r = admin.post("/admin/set", json={"model": "a:7b", "key": "cpu_fallback", "value": "off"})
    assert r.status_code == 200 and settings.models["a:7b"].cpu_fallback is False
    admin.post("/admin/scheduler/set", json={"key": "auto_demote", "value": "off"})
    assert settings.scheduler.auto_demote == "off"


# ── phase 6: CLI and terminal UI ─────────────────────────────────────────────

def _congested(box_):
    """A day of congestion: small:1b failing (breaker open, demote due), a:7b and b:7b thrashing."""
    settings, manager, host = box_
    _config(settings)
    manager._ram_reader = lambda: {"available": 100 * GB}
    for _ in range(3):
        manager.congestion_event("small:1b", "oom_failed", client="pawn", need={0: 4 * GB})
    manager.congestion_event("a:7b", "thrash", partner="b:7b")
    manager.congestion_event("b:7b", "thrash", partner="a:7b")
    manager.congestion.add("a:7b", "estimate", need={0: 6 * GB}, measured={0: 7 * GB})
    b = manager.breaker("small:1b")
    b.state, b.until, b.trips, b.reason = "open", time.time() + 90, 1, "oom_failed: does not fit"
    return settings, manager, host


def test_cli_congestion(box, monkeypatch, capsys):
    from sallama import cli

    settings, manager, host = _congested(box)
    admin = TestClient(create_admin_app(settings, manager.store, manager))

    class Client:
        def __init__(self, _settings):
            pass

        def call(self, method, path, **kwargs):
            r = admin.request(method, path, **kwargs)
            if r.status_code >= 400:
                raise SystemExit(f"error: {r.json().get('error')}")
            return r.json()

    monkeypatch.setattr(cli, "AdminClient", Client)
    argv = ["--config", str(settings.config_path)]
    assert cli.main([*argv, "congestion"]) == 0
    out = capsys.readouterr().out
    assert "memory congestion, last 24h00m" in out
    assert "breaker open: small:1b (trip 1, " in out
    assert "FAILED" in out and "THRASH" in out and "WORKOOM" not in out  # only columns with counts
    line = next(l for l in out.splitlines() if l.startswith("small:1b"))
    assert "3" in line and "pawn 3" in line
    assert "a:7b and b:7b evicted each other 2 times" in out
    assert "(sallama congestion apply small:1b)" in out
    assert "recent:" in out and "oom_failed" in out
    assert cli.main([*argv, "congestion", "reset", "small:1b"]) == 0
    assert "closed: small:1b" in capsys.readouterr().out and manager.breakers == {}
    assert cli.main([*argv, "congestion", "apply", "small:1b"]) == 0
    assert "small:1b: device cpu, pinned" in capsys.readouterr().out
    assert "device: cpu" in settings.config_path.read_text()
    assert cli.main([*argv, "congestion", "show", "a:7b", "--since", "1m", "--events", "0"]) == 0
    out = capsys.readouterr().out
    assert "last 60s" in out and "small:1b" not in out and "recent:" not in out


def test_tui_congestion_tab(box, monkeypatch):
    import httpx
    from textual.widgets import TabbedContent

    from sallama.tui import Confirm, SallamaTop

    settings, manager, host = _congested(box)
    monkeypatch.setattr("sallama.admin.gpu_status", host.read)  # not the real nvidia-smi, once a second
    transport = httpx.ASGITransport(app=create_admin_app(settings, manager.store, manager))

    async def go():
        app = SallamaTop(settings, transport=transport)
        async with app.run_test(size=(160, 40)) as pilot:
            async def until(cond, what, timeout=30.0):  # textual is slow on a busy box
                deadline = asyncio.get_running_loop().time() + timeout
                while not cond():
                    assert asyncio.get_running_loop().time() < deadline, f"timed out: {what}"
                    await pilot.pause(0.05)

            await pilot.press("6")
            await until(lambda: app.query_one(TabbedContent).active == "congestion", "tab")
            cong, advice = app.query_one("#cong"), app.query_one("#advice")
            await until(lambda: cong.row_count == 3 and advice.row_count >= 2, "tables filled")
            assert app.query_one("#cevents").row_count == 5
            assert app.advice[0]["kind"] == "demote" and app.advice[0]["model"] == "small:1b"
            keys = [cong.coordinate_to_cell_key((i, 0)).row_key.value for i in range(cong.row_count)]
            assert keys[0] == "small:1b"  # failures first
            cong.focus()
            cong.move_cursor(row=0)
            await pilot.press("b")
            await until(lambda: isinstance(app.screen, Confirm) and app.screen.query("#yes"), "confirm close")
            await pilot.click("#yes")
            await until(lambda: manager.breakers == {} and not isinstance(app.screen, Confirm), "breaker closed")
            await until(lambda: advice.row_count >= 1, "advice back")
            await pilot.pause(0.5)  # let the click's last events drain: they would answer the next dialog
            advice.focus()
            advice.move_cursor(row=0)
            for _ in range(10):  # if they were late all the same, ask again
                await pilot.press("A")
                await pilot.pause(0.5)
                if isinstance(app.screen, Confirm) and app.screen.query("#yes"):
                    break
            assert isinstance(app.screen, Confirm), "confirm apply"
            await pilot.click("#yes")
            await until(lambda: settings.models.get("small:1b") is not None
                        and settings.models["small:1b"].device == "cpu", "moved to the CPU")
            await pilot.press("4")
            await until(lambda: app.query_one("#knobs").row_count == 28, "knobs with congestion rows")

    asyncio.run(go())
    assert only(manager, "demoted_cpu").detail == "by admin: device cpu, pin on"
