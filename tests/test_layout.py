"""M7: memory layouts. Experts in RAM rather than unloading a model in use."""

from __future__ import annotations

import asyncio
import time

import pytest

from sallama import gguf
from sallama.config import ModelSettings, Settings, load_settings
from sallama.config_edit import validate, validate_scheduler
from sallama.engine import ModelSpec, OutOfMemory, build_argv
from sallama.layout import context_step, expert_steps, least_offload, parse_offload
from sallama.manager import ModelManager
from sallama.scheduler import devices_of, kv_bytes

from helpers import GB, FakeGpuHost, add_model, make_gguf, model_store

LAYERS = 30
MOE, DENSE, SMALL = "moe:26b", "dense:27b", "small:1b"
SIZES = {MOE: 18 * GB, DENSE: 10 * GB, SMALL: 2 * GB}
EXPERTS = {f"blk.{i}.ffn_down_exps.weight": 32 for i in range(LAYERS)}


@pytest.fixture
def box(tmp_path):
    """Two 16 GB cards; a mixture-of-experts model on both (half a GB of
    experts a layer) and a dense one on GPU0, as gemma4:26b and bonsai-2:27b."""
    settings = Settings(home=tmp_path)
    sch = settings.scheduler
    sch.min_residency, sch.parking, sch.affinity, sch.load_wait = 0, False, False, 0.6
    sch.safety_adaptive = False
    settings.single_gpu_max_bytes = 1 << 40
    settings.models[MOE] = ModelSettings()
    store = model_store(tmp_path)
    add_model(store, MOE, embedding=False, tensors=EXPERTS)
    add_model(store, DENSE, embedding=False)
    add_model(store, SMALL, embedding=False)
    host = FakeGpuHost(dict(SIZES))
    host.expert_layer[MOE] = GB // 2
    ram = {"available": 100 * GB}
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read, ram_reader=lambda: ram)

    plain_spec = manager.spec

    def spec(model):  # a model larger than a card uses both, by file size on a real box
        s = plain_spec(model)
        if model.name.display == MOE and not manager._own_device(model):
            s.device = "CUDA0,CUDA1"
        return s

    def estimate(model, spec, gpus, cap=True):
        devs = devices_of(spec.device)
        size = host.sizes[model.name.display] - spec.cpu_moe * host.expert_layer.get(model.name.display, 0)
        return {d: size // len(devs) for d in devs}

    manager.spec, manager.estimate = spec, estimate
    return settings, manager, host, ram


def run(manager, fn):
    async def go():
        try:
            return await fn()
        finally:
            await manager.shutdown()

    return asyncio.run(go())


async def ask(manager, name):
    async with manager.use(name) as lease:
        return lease.spec


def reasons(manager):
    return [e.reason for e in manager.congestion.recent if e.reason != "estimate"]


# ── pieces ───────────────────────────────────────────────────────────────────

def test_tensors_from_gguf(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(make_gguf({"general.architecture": "x"}, {
        "token_embd.weight": 64, "per_layer_token_embd.weight": 96, "blk.0.ffn_up_exps.weight": 32,
        "blk.0.ffn_down_exps.weight": 64, "blk.0.attn_k.weight": 32, "blk.1.ssm_a": 32, "blk.1.ffn_up_exps.weight": 128,
    }))
    t = gguf.read_tensors(path)
    assert t.experts == (96, 128) and t.recurrent == {1} and t.host == 96
    assert t.offloaded(1) == 96 and t.offloaded(9) == 224 and t.offloaded(0) == 0


def test_recurrent_layers_hold_no_kv():
    meta = {"general.architecture": "x", "x.block_count": 4, "x.attention.head_count": 8, "x.embedding_length": 512}
    full = kv_bytes(meta, 1024, 1, [])
    assert kv_bytes(meta, 1024, 1, [], recurrent=frozenset({0, 1, 2})) == full // 4


def test_least_offload_picks_the_fewest_layers_then_the_roomier_gpu():
    def need(d, n):
        return {d: 100 - 10 * n}

    assert expert_steps(8) == [3, 6, 8] and expert_steps(0) == []
    got = least_offload(9, [0, 1], {0: 45, 1: 75}, need, ram_of=lambda n: n, ram_budget=None)
    assert (got.device, got.layers) == (1, 3)
    assert least_offload(9, [0, 1], {0: 45, 1: 75}, need, ram_of=lambda n: n, ram_budget=2) is None
    assert least_offload(9, [0], {0: 5}, need, ram_of=lambda n: n, ram_budget=None) is None


def test_context_step():
    assert context_step(10_000, 32768, 131072) == 32768
    assert context_step(40_000, 32768, 131072) == 65536
    assert context_step(70_000, 32768, 131072) == 131072
    assert context_step(999_999, 32768, 100_000) == 100_000
    assert context_step(5000, 65536, 32768) == 65536  # a configured size above the limit stays


def test_engine_flags():
    spec = ModelSpec("m", "completion", weights="/w", ctx_size=1024, device="CUDA1", cpu_moe=12,
                     extra_args=["--tensor-split", "70,30", "--flash-attn", "on"])
    argv = build_argv(spec, "llama-server", 1)
    assert argv[argv.index("--n-cpu-moe") + 1] == "12" and "--ubatch-size" in argv
    assert "--tensor-split" not in argv and "70,30" not in argv and "--flash-attn" in argv
    spec.device, spec.cpu_moe = "CUDA0,CUDA1", 0
    argv = build_argv(spec, "llama-server", 1)
    assert "--tensor-split" in argv and "--n-cpu-moe" not in argv


def test_parked_caches_survive_a_layout_but_measured_memory_does_not():
    a = ModelSpec("m", "completion", weights="/w", ctx_size=32768, extra_args=["--tensor-split", "70,30"])
    b = ModelSpec("m", "completion", weights="/w", ctx_size=65536, cpu_moe=9, device="CUDA1")
    assert a.fingerprint() == b.fingerprint() and a.memory_id() != b.memory_id()


def test_settings(tmp_path):
    assert parse_offload(False) == "off" and parse_offload("12") == 12 and validate("offload", "AUTO") == "auto"
    assert validate("ctx_max", "128k") == 131072 and validate_scheduler("ctx_max", "64k") == 65536
    for bad in ("some", 0, -3):
        with pytest.raises(ValueError):
            parse_offload(bad)
    with pytest.raises(ValueError):
        validate_scheduler("offload", 12)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  a:1b: {offload: 9, ctx_max: 64k}\n"
                   "scheduler: {offload: off, offload_max_ram_gb: 20, offload_protect: 5m, ctx_max: 256k}\n")
    s = load_settings(cfg)
    assert s.models["a:1b"].offload == 9 and s.models["a:1b"].ctx_max == 65536
    assert (s.scheduler.offload, s.scheduler.offload_max_ram_bytes, s.scheduler.offload_protect,
            s.scheduler.ctx_max) == ("off", 20 * GB, 300, 262144)


# ── planning ─────────────────────────────────────────────────────────────────

def test_full_gpu_when_there_is_room(box):
    _, manager, _, _ = box
    spec = run(manager, lambda: ask(manager, MOE))
    assert spec.cpu_moe == 0 and spec.device == "CUDA0,CUDA1"


def test_two_models_in_turn_stay_loaded(box):
    """The case in the logs: each request unloaded the other model."""
    _, manager, host, _ = box

    async def go():
        for _ in range(4):
            await ask(manager, MOE)
            await ask(manager, DENSE)
        assert set(manager._loaded) == {MOE, DENSE}
        spec = manager._loaded[MOE].spec
        assert spec.device == "CUDA1" and spec.cpu_moe == 6  # 15 GB of 15.7 free
        # MOE on both cards, unloaded once for DENSE, then for good beside it.
        assert reasons(manager).count("evicted_for") == 1 and "thrash" not in reasons(manager)
        assert reasons(manager).count("offloaded") == 1
        assert len(host.engines) == 3

    run(manager, go)


def test_a_model_nobody_uses_is_unloaded_instead(box):
    _, manager, _, _ = box

    async def go():
        await ask(manager, DENSE)
        manager._loaded[DENSE].last_used -= 3600
        spec = await ask(manager, MOE)
        assert spec.cpu_moe == 0 and DENSE not in manager._loaded

    run(manager, go)


def test_beside_a_pinned_model(box):
    settings, manager, _, _ = box
    settings.models[DENSE] = ModelSettings(pin=True)

    async def go():
        await ask(manager, DENSE)
        manager._loaded[DENSE].last_used -= 3600
        assert (await ask(manager, MOE)).cpu_moe == 6
        assert DENSE in manager._loaded

    run(manager, go)


@pytest.mark.parametrize("change", ["off", "model_off", "both_cards", "by_hand", "no_ram", "ram_cap"])
def test_limits_and_the_users_settings_win(box, change):
    settings, manager, _, ram = box
    if change == "off":
        settings.scheduler.offload = "off"
    elif change == "model_off":
        settings.models[MOE].offload = "off"
    elif change == "both_cards":
        settings.models[MOE].device = "CUDA0,CUDA1"
    elif change == "by_hand":
        settings.models[MOE].extra_args = ["--n-cpu-moe", "2"]
    elif change == "no_ram":
        ram["available"] = 17 * GB  # 1 GB above the reserve
    else:
        settings.scheduler.offload_max_ram_bytes = 10
        manager.tensors(manager.store.get(MOE))  # 32 bytes a layer in the test file

    async def go():
        await ask(manager, DENSE)
        try:
            spec = await ask(manager, MOE)
        except OutOfMemory:
            return
        assert spec.cpu_moe == 0

    if change == "no_ram":
        t = manager.tensors(manager.store.get(MOE))
        manager._tensors = {k: gguf.Tensors(tuple([GB // 2] * LAYERS)) for k in manager._tensors}
        assert t.experts
    run(manager, go)
    assert "offloaded" not in reasons(manager)


def test_own_gpu_is_kept(box):
    settings, manager, _, _ = box
    settings.models[MOE].device = "CUDA0"

    async def go():
        await ask(manager, DENSE)
        spec = await ask(manager, MOE)
        assert spec.device == "CUDA0" and spec.cpu_moe >= 24 and DENSE in manager._loaded

    run(manager, go)


def test_more_in_ram_when_the_estimate_was_low(box):
    _, manager, host, _ = box

    async def go():
        await ask(manager, DENSE)
        host.sizes[MOE] += 2 * GB  # what it really takes; the estimate is patched to follow, so freeze it
        real = manager.estimate
        manager.estimate = lambda m, s, g, cap=True: {
            d: b - (2 * GB if m.name.display == MOE else 0) for d, b in real(m, s, g).items()}
        spec = await ask(manager, MOE)
        assert spec.cpu_moe > 6 and DENSE in manager._loaded
        assert "oom_retry" in reasons(manager) and "evicted_for" not in reasons(manager)

    run(manager, go)


def test_back_to_the_gpu_when_there_is_room(box):
    settings, manager, _, _ = box

    async def go():
        await ask(manager, DENSE)
        await ask(manager, MOE)
        item = manager._loaded[MOE]
        assert item.spec.cpu_moe and not manager.pending_restart(item)
        await manager.unload(DENSE)
        await manager._restore_full()
        assert manager._loaded[MOE] is item  # just loaded, just used
        item.engine.loaded_at -= 3600
        await manager._restore_full()
        assert manager._loaded[MOE] is item  # used a moment ago
        item.last_used = time.time() - 120
        used = item.last_used
        item.inflight = 1
        await manager._restore_full()
        assert manager._loaded[MOE] is item  # busy
        item.inflight = 0
        await manager._restore_full()
        after = manager._loaded[MOE]
        assert after.spec.cpu_moe == 0 and after.last_used == used
        assert "restored_full" in reasons(manager)

    run(manager, go)


def test_no_move_back_without_room(box):
    _, manager, _, _ = box

    async def go():
        await ask(manager, DENSE)
        await ask(manager, MOE)
        item = manager._loaded[MOE]
        item.engine.loaded_at -= 3600
        item.last_used = time.time() - 120
        await manager._restore_full()
        assert manager._loaded[MOE] is item

    run(manager, go)


def test_a_fixed_number_of_layers(box):
    settings, manager, _, _ = box
    settings.models[MOE].offload = 10
    spec = run(manager, lambda: ask(manager, MOE))
    assert spec.cpu_moe == 10


def test_estimate_counts_what_stays_in_ram(tmp_path):
    settings = Settings(home=tmp_path)
    store = model_store(tmp_path)
    mb = 10**6
    add_model(store, MOE, embedding=False, tensors={
        "token_embd.weight": mb, **{f"blk.{i}.ffn_up_exps.weight": mb for i in range(4)}})
    manager = ModelManager(settings, store, gpu_reader=lambda: [])
    model = store.get(MOE)
    from dataclasses import replace

    spec = manager.spec(model)
    gpus = [{"index": 0, "total": 16 * GB}, {"index": 1, "total": 16 * GB}]
    full = manager.estimate(model, spec, gpus)[0]
    settings.models[MOE] = ModelSettings(extra_args=["--n-cpu-moe", "3"])
    assert full - manager.estimate(model, manager.spec(model), gpus)[0] == 3 * mb
    part = manager.estimate(model, replace(spec, cpu_moe=3), gpus)[0]
    assert part == full - 3 * mb + 400 * 2**20


BIG = "wide:9b"


def test_a_model_that_can_shrink_gives_way_at_once(box):
    """Even just loaded: it comes back smaller, and both stay."""
    settings, manager, host, _ = box
    settings.scheduler.min_residency = 60
    add_model(manager.store, BIG, embedding=False)
    host.sizes[BIG] = 9 * GB

    async def go():
        await ask(manager, DENSE)
        assert (await ask(manager, MOE)).cpu_moe == 6  # 15 of 16 GB on GPU1
        await ask(manager, BIG)
        assert set(manager._loaded) == {DENSE, BIG}
        assert (await ask(manager, MOE)).cpu_moe > 6
        loads = len(host.engines)
        for name in (DENSE, BIG, MOE) * 2:
            await ask(manager, name)
        assert set(manager._loaded) == {DENSE, BIG, MOE} and len(host.engines) == loads
        assert "thrash" not in reasons(manager)

    run(manager, go)


def test_it_does_not_give_way_for_nothing(box):
    """No room for both even with all its experts in RAM: usual rules."""
    settings, manager, host, _ = box
    settings.scheduler.min_residency = 60
    add_model(manager.store, BIG, embedding=False)
    host.sizes[BIG] = 15 * GB
    host.expert_layer[MOE] = GB // 5  # 12 GB at the least

    async def go():
        await ask(manager, DENSE)
        await ask(manager, MOE)
        with pytest.raises(OutOfMemory):
            await ask(manager, BIG)
        assert set(manager._loaded) == {DENSE, MOE}
        assert len(host.engines) <= 5  # it waited, rather than start over and over

    run(manager, go)


def test_a_squeezed_model_moves_back_and_its_size_is_not_remembered(box):
    """llama-server put some layers in RAM because memory was short."""
    _, manager, host, _ = box
    host.fit = True
    host.external[0] = host.external[1] = 8 * GB

    async def go():
        await ask(manager, DENSE)
        item = manager._loaded[DENSE]
        assert item.engine.offload()[0] < item.engine.offload()[1] and "partial_offload" in reasons(manager)
        await manager._measure(DENSE, item.engine, item.spec, {0: 10 * GB})
        assert manager.measured == {}
        item.engine.loaded_at -= 3600
        item.last_used = time.time() - 120
        await manager._restore_full()
        assert manager._loaded[DENSE] is item  # still no room
        host.external.clear()
        await manager._restore_full()
        after = manager._loaded[DENSE]
        assert after is not item and after.engine.offload() == (host.layers, host.layers)
        assert "restored_full" in reasons(manager)
        await manager._measure(DENSE, after.engine, after.spec, {0: 10 * GB})
        assert list(manager.measured.values()) == [{0: 10 * GB}]

    run(manager, go)
