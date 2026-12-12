"""Session affinity and per-slot parking (M3)."""

from __future__ import annotations

import asyncio
import contextlib
import json

from sallm_server import sessions
from sallm_server.cooldown import Parking
from sallm_server.engine import ModelSpec, build_argv

from test_chat import FakeResponse
from test_scheduler import GPUEngine, sched  # noqa: F401 (fixture)


# ── keys ─────────────────────────────────────────────────────────────────────

def conv(first: str, *more: str, system: str = "You are pawn.") -> list[dict]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": first}]
    for i, text in enumerate(more):
        msgs += [{"role": "assistant", "content": f"reply {i}"}, {"role": "user", "content": text}]
    return msgs


def test_session_key_is_stable_across_turns():
    one = sessions.from_messages(None, conv("hello"))
    three = sessions.from_messages(None, conv("hello", "and then?", "ok"))
    other = sessions.from_messages(None, conv("something else"))
    assert one.key == three.key and one.key.startswith("d:")
    assert other.key != one.key and other.prefix == one.prefix  # same system prompt
    assert three.chars > one.chars
    assert sessions.from_messages(None, conv("x", system="Other.")).prefix != one.prefix


def test_session_header_wins_and_reserve():
    s = sessions.from_messages(" chat-42 ", conv("hello"), max_tokens=100)
    assert s.key == "h:chat-42" and s.reserve == 100
    assert s.need_tokens == s.chars // sessions.CHARS_PER_TOKEN + 100
    assert sessions.from_messages(None, conv("hello")).reserve == sessions.DEFAULT_RESERVE
    p = sessions.from_prompt(None, "<|im_start|>system\nhi" + "x" * 20000)
    assert p.key == sessions.from_prompt(None, "<|im_start|>system\nhi" + "x" * 20000 + "more").key
    assert sessions.file_name("h:a/b") .startswith("s-") and "/" not in sessions.file_name("h:a/b")


def test_engine_cache_off_when_server_owns_slots(tmp_path):
    spec = ModelSpec("m", "completion", tmp_path / "w", 4096, parallel=2, own_slots=True)
    argv = build_argv(spec, "llama-server", 1)
    assert argv[argv.index("--cache-ram") + 1] == "0"
    spec.own_slots = False
    assert "--cache-ram" not in build_argv(spec, "llama-server", 1)


# ── against a fake engine with slots ─────────────────────────────────────────

class SlotEngine(GPUEngine):
    """Fills the slot named by id_slot with the conversation's size."""

    sizes = {"A": 3000, "B": 2500, "C": 1000}

    def __init__(self, spec):
        super().__init__(spec)
        self.slot_tokens = {i: 0 for i in range(spec.parallel)}
        self.erased: list[int] = []
        self.saved: list[int] = []

    async def save_slot(self, slot, filename):
        self.saved.append(slot)
        return await super().save_slot(slot, filename)

    async def erase_slot(self, slot):
        self.erased.append(slot)
        n, self.slot_tokens[slot] = self.slot_tokens[slot], 0
        return {"n_erased": n}

    @contextlib.asynccontextmanager
    async def stream(self, path, body):
        self.bodies.append((path, body))
        first = next(m["content"] for m in body["messages"] if m["role"] == "user")
        size = self.sizes.get(first, 100)
        self.slot_tokens[body["id_slot"]] = size
        yield FakeResponse([
            {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": size - 7, "completion_tokens": 7}},
        ])


def ask(api, first, *, header=None, model="chat:7b", content=None):
    msgs = conv(first)
    if content:
        msgs[-1]["content"] = first  # key stays; size comes from the system prompt
        msgs[0]["content"] = content
    r = api.post("/api/chat", json={"model": model, "stream": False, "messages": msgs},
                 headers={"X-Session-Id": header} if header else {})
    assert r.status_code == 200, r.text
    return r.json()


def engine_of(manager) -> SlotEngine:
    return manager._loaded["chat:7b"].engine


def test_each_conversation_keeps_its_slot(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    ask(api, "A")
    ask(api, "B")
    ask(api, "A")
    ask(api, "B")
    eng = engine_of(manager)
    assert [b["id_slot"] for _, b in eng.bodies] == [0, 1, 0, 1]
    assert eng.saved == [] and eng.erased == []  # both fit: nothing parked
    st = {m["name"]: m for m in admin.get("/admin/state").json()["loaded"]}["chat:7b"]
    assert [s["tokens"] for s in st["sessions"]] == [3000, 2500]
    [req] = manager.stats.recent(1, kind="request")
    assert req["slot"] == 1


def test_slot_given_to_another_conversation_is_parked_and_restored(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    admin.post("/admin/set", json={"model": "chat:7b", "key": "parallel", "value": "1"})
    ask(api, "A")
    ask(api, "B")  # A's cache leaves slot 0 for a file
    eng = engine_of(manager)
    assert eng.saved == [0]
    a = sessions.from_messages(None, conv("A")).key
    assert manager.parking.get("chat:7b", a).tokens == 3000
    ask(api, "A")  # B parked, A restored before the request
    assert eng.saved == [0, 0] and eng.restored == [(0, 3000)]
    assert manager.parking.get("chat:7b", a) is None  # back in the engine
    item = manager._loaded["chat:7b"]
    assert item.parks == 2 and item.restores == 1
    [req] = manager.stats.recent(1, kind="request")
    assert req["restored"] == 3000
    st = {m["name"]: m for m in admin.get("/admin/state").json()["loaded"]}["chat:7b"]
    assert st["parked"]["sessions"] == 1 and st["parks"] == 2


def test_small_caches_are_not_parked(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    admin.post("/admin/set", json={"model": "chat:7b", "key": "parallel", "value": "1"})
    ask(api, "tiny")  # 100 tokens < park_min_tokens
    ask(api, "B")
    assert engine_of(manager).saved == []


def test_header_session_and_concurrent_turns(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    ask(api, "A", header="s1")
    ask(api, "C", header="s1")  # same session id, other content: same slot
    eng = engine_of(manager)
    assert [b["id_slot"] for _, b in eng.bodies] == [0, 0]

    s = sessions.from_messages("s1", conv("A"))

    async def both():
        async with manager.use("chat:7b", session=s) as one:
            async with manager.use("chat:7b", session=s) as two:
                return one.slot, two.slot

    assert api.portal.call(both) == (0, 1)  # a second turn in flight takes the other slot
    assert [st.owner for st in manager._loaded["chat:7b"].slots] == ["h:s1", "h:s1"]


def test_full_pool_parks_and_erases_idle_slots(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    admin.post("/admin/set", json={"model": "chat:7b", "key": "ctx_size", "value": "8192"})
    ask(api, "A")  # 3000 tokens in slot 0
    # B's prompt is ~4,000 tokens by estimate, + 4,096 for the reply: with A
    # it would not fit in 8,192.
    ask(api, "B", content="x" * 12000)
    eng = engine_of(manager)
    assert [b["id_slot"] for _, b in eng.bodies] == [0, 1]
    assert eng.saved == [0] and eng.erased == [0]
    assert manager._loaded["chat:7b"].slots[0].owner == ""


def test_unload_parks_by_conversation_and_reload_keeps_owners(sched):  # noqa: F811
    api, admin, settings, manager = sched
    manager._engine_factory = SlotEngine
    ask(api, "A")
    ask(api, "B")
    admin.post("/admin/unload", json={"model": "chat:7b"})
    parked = manager.parking.summary("chat:7b")
    assert parked["slots"] == 2 and parked["sessions"] == 2 and parked["tokens"] == 5500
    ask(api, "B")
    eng = engine_of(manager)
    assert sorted(eng.restored) == [(0, 3000), (1, 2500)]  # both back at load, each in its slot
    assert eng.bodies[-1][1]["id_slot"] == 1  # B found its own slot: no restore, no park
    assert eng.saved == []


def test_reads_m2_parked_format(tmp_path):
    folder = tmp_path / "ram" / "chat_7b" / "f1"
    folder.mkdir(parents=True)
    (folder / "slot0.bin").write_bytes(b"x" * 10)
    (folder / "parked.json").write_text(json.dumps({
        "model": "chat:7b", "fingerprint": "f1", "saved_at": 1e9,
        "slots": [{"slot": 0, "tokens": 10, "bytes": 10}, {"slot": 1, "tokens": 5, "bytes": 5}],
        "on_disk": False}))
    p = Parking(tmp_path / "ram", tmp_path / "disk")
    [ps] = p.entries["chat:7b"].slots  # slot1.bin is missing: dropped
    assert (ps.file, ps.slot, ps.session, ps.tokens) == ("slot0.bin", 0, "", 10)

    class E:
        restored = []

        async def restore_slot(self, slot, filename):
            E.restored.append((slot, filename))
            return {"n_restored": 10}

    tokens, owners = asyncio.run(p.restore("chat:7b", "f1", E(), parallel=2))
    assert tokens == 10 and owners == {0: ""} and E.restored == [(0, "slot0.bin")]
    assert p.summary("chat:7b") is None and not (folder / "slot0.bin").exists()
