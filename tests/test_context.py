"""M7: chat contexts grow when a request needs more room."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from sallama.api import create_app
from sallama.config import ModelSettings, Settings
from sallama.engine import UpstreamError
from sallama.manager import ModelManager

from helpers import GB, FakeGpuHost, add_model, model_store
from test_layout import EXPERTS

CHAT, BIG = "chat:7b", "wide:7b"
K = 1024


def tokens(body) -> int:
    text = body.get("prompt") or "".join(str(m.get("content")) for m in body["messages"])
    return len(text) // 4


@pytest.fixture
def plain(tmp_path):
    settings = Settings(home=tmp_path)
    sch = settings.scheduler
    sch.min_residency, sch.parking, sch.affinity, sch.load_wait, sch.safety_adaptive = 0, False, False, 1.0, False
    store = model_store(tmp_path)
    add_model(store, CHAT, embedding=False, ctx=1 << 20)
    add_model(store, BIG, embedding=False, ctx=1 << 20)
    host = FakeGpuHost({CHAT: 4 * GB, BIG: 4 * GB})
    counted = []

    def engine(spec):
        e = host.engine(spec)

        async def request(path, body):
            n = tokens(body)
            if n >= spec.ctx_size:
                raise UpstreamError(400, f"request ({n} tokens) exceeds the available context size "
                                         f"({spec.ctx_size} tokens), try increasing it")
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": n, "completion_tokens": 1}}

        async def tokenize(text):
            counted.append(len(text))
            return [0] * (len(text) // 4)

        e.request, e.tokenize = request, tokenize
        return e

    manager = ModelManager(settings, store, engine_factory=engine, gpu_reader=host.read,
                           ram_reader=lambda: {"available": 100 * GB})

    def estimate(model, spec, gpus, cap=True):  # 4 GB and 2 GB per 32k of context
        from sallama.scheduler import devices_of

        devs = devices_of(spec.device)
        return {d: 4 * GB + 2 * GB * spec.ctx_size // (32 * K) for d in devs}

    manager.estimate = estimate
    return settings, manager, counted


@pytest.fixture
def box(plain):
    settings, manager, counted = plain
    with TestClient(create_app(settings, manager=manager)) as client:
        yield settings, manager, client, counted


def post(client, n_tokens, model=CHAT, **extra):
    return client.post("/v1/chat/completions", json={
        "model": model, "max_tokens": 100, "messages": [{"role": "user", "content": "word" * n_tokens}], **extra})


def reasons(manager):
    return [e.reason for e in manager.congestion.recent if e.reason != "estimate"]


def test_grows_and_keeps_the_size(box):
    _, manager, client, _ = box
    assert post(client, 100).headers["x-context-window"] == str(32 * K)
    r = post(client, 40 * K)
    assert r.status_code == 200 and r.headers["x-context-window"] == str(64 * K)
    assert reasons(manager) == ["ctx_grown"]
    assert not manager.pending_restart(manager._loaded[CHAT])
    assert post(client, 100).headers["x-context-window"] == str(64 * K)
    client.portal.call(manager.unload, CHAT)
    assert post(client, 100).headers["x-context-window"] == str(32 * K)


def test_first_load_is_large_enough(box):
    _, manager, client, _ = box
    assert post(client, 50 * K).headers["x-context-window"] == str(64 * K)
    assert manager.stats.recent(10, kind="unload") == []


def test_near_the_limit_the_engine_counts(box):
    _, _, client, counted = box
    post(client, 100)
    assert counted == []  # far from the limit: no need
    assert post(client, 27 * K).headers["x-context-window"] == str(32 * K)
    assert len(counted) == 1


def test_grows_after_the_engine_says_too_long(box):
    """The estimate said it fits; the engine's own count decides."""
    _, manager, client, _ = box

    async def too_few(loaded, needs, current, real=manager._context_needed):
        return await real(loaded, needs, current) if needs.get("exact") else (10, 110)

    manager._context_needed = too_few
    r = post(client, 40 * K)
    assert r.status_code == 200 and r.headers["x-context-window"] == str(64 * K)


def test_refused_beyond_the_limit(box):
    settings, manager, client, _ = box
    settings.models[CHAT] = ModelSettings(ctx_max=64 * K)
    r = post(client, 90 * K)
    assert r.status_code == 400 and "exceeds the available context" in r.text
    assert "ctx_refused" in reasons(manager) and "ctx_grown" not in reasons(manager)


def test_refused_when_no_card_could_hold_it(box):
    settings, manager, client, _ = box
    settings.scheduler.ctx_max = 512 * K
    assert post(client, 200 * K).status_code == 400  # 256k needs 20 GB
    assert post(client, 100 * K).status_code == 200  # 128k needs 12
    show = client.post("/api/show", json={"model": CHAT}).json()
    assert show["context_window"] == show["context_window_max"] == 128 * K


def test_a_substitute_with_a_larger_window_answers(box):
    settings, manager, client, _ = box
    settings.models[CHAT] = ModelSettings(ctx_max=32 * K, substitutes=[BIG])
    settings.models[BIG] = ModelSettings(ctx_size=128 * K)
    post(client, 10, BIG)
    r = post(client, 60 * K)
    assert r.status_code == 200 and r.headers["x-sallama-served-by"] == BIG


def test_num_ctx_is_read_from_the_options():
    from sallama.api import _note_num_ctx
    from sallama.scheduler import RequestInfo, current_request

    info = RequestInfo()
    token = current_request.set(info)
    try:
        _note_num_ctx({"options": {"num_ctx": 65536}})
        assert info.num_ctx == 65536
        _note_num_ctx({"options": {"num_ctx": "x"}})
    finally:
        current_request.reset(token)


def test_num_ctx_is_followed(plain):
    _, manager, _ = plain
    from sallama.scheduler import RequestInfo, current_request

    async def ask(num_ctx):
        current_request.set(RequestInfo(num_ctx=num_ctx))
        async with manager.use(CHAT) as lease:
            return lease.spec.ctx_size

    async def go():
        try:
            return [await ask(n) for n in (2048, 60 * K, 4096, 1 << 30)]
        finally:
            await manager.shutdown()

    assert asyncio.run(go()) == [32 * K, 64 * K, 64 * K, 128 * K]


def test_waits_for_running_requests(plain):
    settings, manager, _ = plain
    from sallama.scheduler import RequestInfo, current_request

    async def ask(n, hold=0.0):
        current_request.set(RequestInfo(num_ctx=n))
        async with manager.use(CHAT) as lease:
            await asyncio.sleep(hold)
            return lease.spec.ctx_size

    async def go():
        try:
            first = asyncio.create_task(ask(0, 0.3))
            await asyncio.sleep(0.1)
            more = [asyncio.create_task(ask(n)) for n in (60 * K, 60 * K, 0)]
            got = [await first, *[await t for t in more]]
            # Too busy for load_wait: refused, and the running one is left alone.
            settings.scheduler.load_wait = 0.2
            slow = asyncio.create_task(ask(0, 1.0))
            await asyncio.sleep(0.1)
            with pytest.raises(Exception, match="busy"):
                await ask(120 * K)
            assert await slow == 64 * K and not manager._growing
            return got
        finally:
            await manager.shutdown()

    # The last one needs no more: it may use the free slot before the reload.
    assert asyncio.run(go())[:3] == [32 * K, 64 * K, 64 * K]
    assert reasons(manager).count("ctx_grown") == 1


def test_a_small_configured_context_is_kept(box):
    settings, _, client, _ = box
    settings.models[CHAT] = ModelSettings(ctx_size=4 * K)
    r = client.post("/v1/chat/completions", json={"model": CHAT, "messages": [{"role": "user", "content": "hi"}]})
    assert r.headers["x-context-window"] == str(4 * K)


def test_images_do_not_count_as_text(box):
    _, _, client, _ = box
    r = client.post("/v1/chat/completions", json={"model": CHAT, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 100_000}}]}]})
    assert r.headers["x-context-window"] == str(32 * K)


def test_parked_caches_longer_than_the_context_wait(tmp_path):
    from sallama.cooldown import Parked, ParkedSlot, Parking

    parking = Parking(tmp_path / "ram", tmp_path / "disk")
    entry = Parked("m", "f")
    entry.slots = [ParkedSlot("a.bin", 50_000, 1, 0.0, "a", 0), ParkedSlot("b.bin", 9_000, 1, 0.0, "b", 1)]
    parking.entries["m"] = entry

    class Engine:
        async def restore_slot(self, slot, name):
            return {"n_restored": 9000}

    got = asyncio.run(parking.restore("m", "f", Engine(), 2, 32768))
    assert got == (9000, {1: "b"}) and [s.session for s in entry.slots] == ["a"]


def test_growth_moves_experts_to_ram(tmp_path):
    """A larger context for a mixture-of-experts model takes the room from its experts."""
    settings = Settings(home=tmp_path)
    settings.scheduler.parking = settings.scheduler.affinity = settings.scheduler.safety_adaptive = False
    settings.models[CHAT] = ModelSettings(device="CUDA0")
    store = model_store(tmp_path)
    add_model(store, CHAT, embedding=False, ctx=1 << 20, tensors=EXPERTS)
    host = FakeGpuHost({CHAT: 10 * GB})
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read,
                           ram_reader=lambda: {"available": 100 * GB})
    manager.estimate = lambda m, s, g, cap=True: {0: 10 * GB + 2 * GB * s.ctx_size // (32 * K) - s.cpu_moe * GB // 2}
    from sallama.scheduler import RequestInfo, current_request

    async def go():
        try:
            out = []
            for n in (0, 120 * K):
                current_request.set(RequestInfo(num_ctx=n))
                async with manager.use(CHAT) as lease:
                    out.append((lease.spec.ctx_size, lease.spec.cpu_moe))
            return out
        finally:
            await manager.shutdown()

    assert asyncio.run(go()) == [(32 * K, 0), (128 * K, 6)]
