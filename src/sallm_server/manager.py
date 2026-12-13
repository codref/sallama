"""Loads, places, queues and unloads models (the M2 scheduler, PLAN.md §4–5).

- Requests wait for their model by priority class: one ``PriorityGate`` per
  model admits as many requests as it has slots, highest class first.
- Loads go one at a time, highest class first, through a global gate. Before
  a load, the scheduler estimates what the model needs on each GPU (or uses
  a measurement from an earlier load) and, if it does not fit in free memory
  (nvidia-smi), unloads the loaded models with the lowest eviction score. A
  model without its own device may go to another GPU when that avoids an
  eviction. If llama-server still runs out of memory, one more model is
  unloaded and the load retried; when only busy or just-loaded models are
  left, the load waits for them.
- Pinned models load at start and are never evicted or unloaded when idle.
- Unloading a chat model parks its prompt caches first; loading it again
  restores them (cooldown.py), so its conversations keep their cache.
- Session affinity (M3): each conversation (``sessions.py``) keeps a slot of
  its own. A slot given to another conversation is parked first, and the
  conversation's cache is restored when it comes back; idle slots are parked
  and erased when the shared KV pool would not hold the next request.
- keep_alive per model or request, as Ollama does.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import gguf
from .config import Settings, parse_keep_alive  # noqa: F401 (re-exported)
from .cooldown import Parking, resident_fraction, warm
from .engine import LlamaServer, ModelSpec, OutOfMemory
from .gpu import gpu_status, ram_status
from .scheduler import (
    PriorityGate, Resident, choose_victims, classify, current_request, devices_of, estimate_vram,
    eviction_score, rank,
)
from .sessions import Session
from .stats import Stats
from .store import Model, Store

log = logging.getLogger(__name__)

TAU = 600.0  # seconds: request rate and "served recently" fade over this
SAFETY = 256 * 2**20  # per GPU, kept free beyond the estimate
PREFILL_S_PER_TOKEN = 0.0002  # rebuilding a lost prompt cache (gemma4:26b: 28k tokens ≈ 4.7 s)
DISK_BYTES_S = 2.5e9  # reading weights that left the page cache
SPILL_SHARE = 0.8  # of a card, for a model that spills to RAM anyway


@dataclass
class Activity:
    """Recent demand for a model."""

    rate: float = 0.0  # requests/s, exponentially weighted
    at: float = 0.0
    top: str = "batch"  # highest class seen within TAU
    top_at: float = 0.0

    def rate_at(self, now: float) -> float:
        return self.rate * math.exp(-(now - self.at) / TAU) if self.at else 0.0

    def top_at_now(self, now: float) -> str:
        return self.top if now - self.top_at <= TAU else "batch"

    def hit(self, now: float, priority: str) -> None:
        self.rate = self.rate_at(now) + 1.0 / TAU
        self.at = now
        if rank(priority) <= rank(self.top_at_now(now)):
            self.top, self.top_at = priority, now


@dataclass
class SlotState:
    """What sallm-server knows of one llama-server slot."""

    owner: str = ""  # session key of the conversation whose cache it holds
    prefix: str = ""  # its system-prompt hash
    busy: bool = False
    used_at: float = 0.0
    tokens: int = 0  # cached tokens; -1 unknown (ask the engine)


@dataclass
class Loaded:
    model: Model
    spec: ModelSpec
    engine: LlamaServer
    keep_alive: float
    last_used: float
    inflight: int = 0
    waiting: int = 0  # loaded for, or queued at, a slot
    auto_placed: bool = False  # moved off its default GPU to avoid an eviction
    restored_tokens: int = 0  # from the parked cache at load
    slots: list[SlotState] = field(default_factory=list)  # with session affinity only
    parks: int = 0  # slots parked to make room for another conversation
    restores: int = 0  # conversations whose parked cache came back

    @property
    def expires_at(self) -> float | None:
        if self.keep_alive < 0:
            return None
        return self.last_used + self.keep_alive


class Lease:
    """What ``use`` yields: the loaded model, plus the request's class, wait
    and slot. The caller sets ``tokens`` (prompt + reply) when it knows them."""

    def __init__(self, loaded: Loaded, priority: str, wait_s: float):
        self.loaded, self.priority, self.wait_s = loaded, priority, wait_s
        self.slot: int | None = None
        self.restored = 0  # tokens of this conversation restored from its parked cache
        self.tokens = -1

    def body(self, body: dict) -> dict:
        """The request body for the engine: pinned to the slot, if any."""
        return body if self.slot is None else {**body, "id_slot": self.slot}

    def __getattr__(self, name):
        return getattr(self.loaded, name)


class ModelManager:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        engine_factory: Callable[[ModelSpec], LlamaServer] | None = None,
        gpu_reader: Callable[[], list[dict]] | None = None,
    ):
        self.settings = settings
        self.store = store
        self._engine_factory = engine_factory or (
            lambda spec: LlamaServer(spec, settings.engine, settings.logs_dir)
        )
        self._gpu_reader = gpu_reader or gpu_status
        self._loaded: dict[str, Loaded] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._gates: dict[str, PriorityGate] = {}
        self._load_gate = PriorityGate(1)
        self._pending: dict[str, list[tuple[float, str]]] = defaultdict(list)
        self._meta: dict[str, dict] = {}
        self._reaper: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._pin_tried: dict[str, float] = {}
        self.loading: set[str] = set()
        self.unloading: set[str] = set()
        self.activity: dict[str, Activity] = defaultdict(Activity)
        self.unloaded_at: dict[str, float] = {}
        self.residency: dict[str, float] = {}
        self.stats = Stats()
        self.started_at = time.time()
        self.parking = Parking(settings.scheduler.park_dir, settings.home / "parked")
        self._measured_path = settings.home / "measured.json"
        self.measured: dict[str, dict[int, int]] = self._read_measured()

    # ── metadata ─────────────────────────────────────────────────────────
    def metadata(self, model: Model) -> dict:
        """GGUF metadata of the model's weights, cached by digest."""
        path = self.store.weights_path(model)  # named by digest, so a stable key
        key = str(path)
        if key not in self._meta:
            self._meta[key] = gguf.read_metadata(path)
        return self._meta[key]

    def kind(self, model: Model) -> str:
        return "embedding" if gguf.is_embedding_model(self.metadata(model)) else "completion"

    def model_settings(self, model: Model):
        return self.settings.model_settings(model.name.display, self.kind(model))

    def pinned(self, model: Model) -> bool:
        try:
            return bool(self.model_settings(model).pin)
        except Exception:
            return False

    def _engine_id(self) -> str:
        return os.path.realpath(self.settings.engine.llama_server)

    def spec(self, model: Model) -> ModelSpec:
        meta = self.metadata(model)
        kind = self.kind(model)
        ms = self.settings.model_settings(model.name.display, kind)
        trained = int(gguf.arch_value(meta, "context_length") or 0) or 4096
        ctx = min(ms.ctx_size or trained, trained)
        own = self.settings.models.get(model.name.display)
        device = ms.device
        if kind != "embedding" and not (own and own.device) and model.size > self.settings.single_gpu_max_bytes:
            device = self.settings.big_model_device
        spec = ModelSpec(
            name=model.name.display,
            kind=kind,
            weights=self.store.weights_path(model),
            ctx_size=ctx,
            parallel=ms.parallel or 1,
            device=device if device not in ("", "auto") else None,
            projector=self.store.projector_path(model) if kind != "embedding" else None,
            draft=self.store.draft_path(model) if kind != "embedding" and ms.draft is not False else None,
            draft_tokens=int(self.store.params(model).get("draft_num_predict") or 3),
            extra_args=list(ms.extra_args),
        )
        if kind != "embedding" and self.settings.scheduler.parking:
            spec.slot_dir = self.parking.ram_dir / spec.name.replace("/", "_").replace(":", "_") / \
                spec.fingerprint(self._engine_id())
        spec.own_slots = kind != "embedding" and self.settings.scheduler.affinity
        return spec

    def context_window(self, model: Model) -> int:
        """Longest request the model takes as served (loaded, or as it would load)."""
        loaded = self._loaded.get(model.name.display)
        return (loaded.spec if loaded is not None else self.spec(model)).ctx_per_slot

    def weight_files(self, model: Model) -> list[Path]:
        files = [self.store.weights_path(model)]
        for extra in (self.store.projector_path(model), self.store.draft_path(model)):
            if extra is not None:
                files.append(extra)
        return files

    @staticmethod
    def _file_size(path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    # ── memory ───────────────────────────────────────────────────────────
    def _measure_key(self, spec: ModelSpec) -> str:
        return f"{spec.name}|{spec.fingerprint(self._engine_id())}|{spec.device or 'all'}"

    def _read_measured(self) -> dict[str, dict[int, int]]:
        try:
            raw = json.loads(self._measured_path.read_text())
            return {k: {int(d): int(b) for d, b in v.items()} for k, v in raw.items()}
        except (OSError, ValueError, AttributeError):
            return {}

    def _write_measured(self) -> None:
        try:
            self._measured_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._measured_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({k: {str(d): b for d, b in v.items()} for k, v in self.measured.items()},
                                      indent=1))
            os.replace(tmp, self._measured_path)
        except OSError as exc:
            log.warning("cannot save measured memory: %s", exc)

    def estimate(self, model: Model, spec: ModelSpec, gpus: list[dict]) -> dict[int, int]:
        """Bytes per GPU index: measured at an earlier load if possible."""
        key = self._measure_key(spec)
        measured = self.measured.get(key)
        if measured:
            return dict(measured)
        # Measured on another single GPU: the same bytes on this one. (gemma4
        # e2b/e4b keep per-layer embeddings in RAM: the formula says 7.5 GB,
        # e4b really takes 4.8 GB.)
        target = devices_of(spec.device, len(gpus) or 2)
        if len(target) == 1:
            prefix = key.rsplit("|", 1)[0] + "|"
            for other, used in self.measured.items():
                if other.startswith(prefix) and len(used) == 1:
                    return {target[0]: next(iter(used.values()))}
        devices = devices_of(spec.device, len(gpus) or 2)
        extras = sum(self._file_size(p) for p in (spec.projector, spec.draft) if p)
        try:
            meta = self.metadata(model)
        except Exception:
            meta = {}
        totals = {g["index"]: g["total"] for g in gpus}
        need = estimate_vram(
            meta, weights=self._file_size(spec.weights), extras=extras, ctx=spec.ctx_size,
            parallel=spec.parallel, extra_args=spec.extra_args, devices=devices,
            totals=totals, embedding=spec.kind == "embedding",
        )
        # Larger than the card: llama-server (--fit) takes what is free and
        # spills the rest to RAM. Ask for most of the card, not more than it
        # has (qwen4:35b-a3b: 20 GB per 16 GB card by estimate, 13.5 + 10.7
        # GB real next to the embedder).
        for d, b in need.items():
            if d in totals and b > totals[d] - SAFETY:
                need[d] = int(totals[d] * SPILL_SHARE)
        return need

    async def _measure(self, key: str, engine, spec: ModelSpec) -> None:
        """Record what the engine really uses per GPU, for the next estimate."""
        await asyncio.sleep(1.0)
        pid = getattr(engine, "pid", None)
        if not pid or not engine.alive:
            return
        gpus = await asyncio.to_thread(self._gpu_reader)
        used = {g["index"]: g["pids"][pid] for g in gpus if pid in g.get("pids", {})}
        if used:
            self.measured[self._measure_key(spec)] = used
            await asyncio.to_thread(self._write_measured)

    def vram_of(self, loaded: Loaded, gpus: list[dict]) -> dict[int, int]:
        pid = getattr(loaded.engine, "pid", None)
        used = {g["index"]: g["pids"][pid] for g in gpus if pid and pid in g.get("pids", {})}
        return used or self.estimate(loaded.model, loaded.spec, gpus)

    def reload_seconds(self, key: str, loaded: Loaded) -> float:
        """Expected cost of bringing a model back after unloading it."""
        load_s = loaded.engine.load_seconds or 5.0
        size = sum(self._file_size(p) for p in self.weight_files(loaded.model))
        res = self.residency.get(key)
        cold = (1 - res) * size / DISK_BYTES_S if res is not None else 0.0
        reprocess = self.stats.max_prompt(key) * PREFILL_S_PER_TOKEN
        if loaded.spec.slot_dir is not None:
            reprocess *= 0.1  # parked and restored
        return load_s + cold + reprocess

    def residents(self, gpus: list[dict], exclude: str | None = None) -> list[Resident]:
        now = time.time()
        out = []
        for key, item in self._loaded.items():
            if key == exclude:
                continue
            act = self.activity[key]
            out.append(Resident(
                name=key, vram=self.vram_of(item, gpus), loaded_at=item.engine.loaded_at or now,
                last_used=item.last_used, rate=act.rate_at(now), top_priority=act.top_at_now(now),
                reload_seconds=self.reload_seconds(key, item), pinned=self.pinned(item.model),
                busy=bool(item.inflight or item.waiting or self._locks[key].locked() or key in self.unloading),
            ))
        return out

    def score(self, key: str, gpus: list[dict]) -> float | None:
        for r in self.residents(gpus):
            if r.name == key:
                return round(eviction_score(r, time.time()), 2)
        return None

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._reaper is None:
            self._reaper = asyncio.create_task(self._reap_loop())
            self._spawn(self._load_pins())

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def shutdown(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper
            self._reaper = None
        for task in list(self._tasks):
            task.cancel()
        for key in list(self._loaded):
            await self.unload(key, "shutdown")  # parks chat caches: they survive a restart

    def running(self) -> list[Loaded]:
        return [l for l in self._loaded.values() if l.engine.alive]

    def default_keep_alive(self, model: Model) -> float:
        ms = self.model_settings(model)
        if ms.pin:
            return -1.0
        return ms.keep_alive if ms.keep_alive is not None else self.settings.keep_alive

    def gate(self, key: str) -> PriorityGate:
        if key not in self._gates:
            self._gates[key] = PriorityGate(1)
        return self._gates[key]

    def queue(self, key: str) -> list[tuple[float, str]]:
        """(since, class) of requests waiting for this model: to load or for a slot."""
        return list(self._pending.get(key, []))

    async def _ensure_loaded(self, model: Model, priority: str) -> Loaded:
        """Caller holds the model's lock."""
        key = model.name.display
        loaded = self._loaded.get(key)
        if loaded is not None and loaded.engine.alive:
            return loaded
        if loaded is not None:  # engine died
            del self._loaded[key]
            self.stats.unload(key, "engine exited")
        spec = self.spec(model)
        self.loading.add(key)
        try:
            await self._load_gate.acquire(priority)
            try:
                spec, auto = await self._make_room(model, spec, priority)
                engine = await self._start(spec, priority)
            finally:
                self._load_gate.release()
        finally:
            self.loading.discard(key)
        self.stats.load(key, engine.load_seconds)
        restored, owners = 0, {}
        if spec.slot_dir is not None:
            try:
                restored, owners = await self.parking.restore(
                    key, spec.fingerprint(self._engine_id()), engine, spec.parallel)
            except Exception as exc:
                log.warning("restoring parked cache of %s failed: %s", key, exc)
        slots = []
        if spec.own_slots:
            slots = [SlotState() for _ in range(spec.parallel)]
            for i in owners:
                if i < len(slots):
                    slots[i].owner, slots[i].tokens = owners[i], -1
        loaded = Loaded(model, spec, engine, self.default_keep_alive(model), time.time(),
                        auto_placed=auto, restored_tokens=restored, slots=slots)
        self._loaded[key] = loaded
        self.gate(key).set_capacity(spec.parallel)
        self.unloaded_at.pop(key, None)
        self._spawn(self._measure(key, engine, spec))
        return loaded

    def _placements(self, model: Model, spec: ModelSpec, gpus: list[dict]) -> list[tuple[ModelSpec, bool]]:
        """The configured placement, then other single GPUs (if allowed)."""
        options = [(spec, False)]
        own = self.settings.models.get(model.name.display)
        if (self.settings.scheduler.move_to_fit and not (own and own.device) and spec.device
                and "," not in spec.device):
            current = devices_of(spec.device, len(gpus))
            for g in gpus:
                if g["index"] not in current:
                    options.append((replace(spec, device=f"CUDA{g['index']}"), True))
        return options

    async def _make_room(self, model: Model, spec: ModelSpec, priority: str) -> tuple[ModelSpec, bool]:
        """Pick a placement and unload what is in its way (by estimate)."""
        gpus = await asyncio.to_thread(self._gpu_reader)
        if not gpus:
            return spec, False  # no GPU readings: rely on the out-of-memory retry
        key = model.name.display
        now = time.time()
        free = {g["index"]: g["total"] - g["used"] - SAFETY for g in gpus}
        residents = self.residents(gpus, exclude=key)
        first = None
        for option, auto in self._placements(model, spec, gpus):
            need = self.estimate(model, option, gpus)
            choice = choose_victims(need, free, residents, now, priority=priority,
                                    min_residency=self.settings.scheduler.min_residency)
            if not choice.victims and choice.enough:
                if auto:
                    log.info("placing %s on %s: fits there without unloading anything", key, option.device)
                return option, auto
            if first is None:
                first = (option, auto, choice, need)
        option, auto, choice, need = first
        for victim in choice.victims:
            log.info("unloading %s to make room for %s (%s)", victim, key, priority)
            await self.unload(victim, f"evicted for {key}")
        if not choice.enough:
            log.info("%s may not fit by estimate (needs %s GB; in the way but kept: %s); trying anyway",
                     key, {d: round(b / 1e9, 1) for d, b in need.items()}, ", ".join(choice.blocked) or "none")
        return option, auto

    async def _start(self, spec: ModelSpec, priority: str):
        deadline = time.monotonic() + self.settings.scheduler.load_wait
        if spec.slot_dir is not None:
            spec.slot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        while True:
            engine = self._engine_factory(spec)
            log.info("loading %s (%s, ctx %d, device %s)", spec.name, spec.kind, spec.ctx_size, spec.device)
            started = time.monotonic()
            try:
                await engine.start()
                return engine
            except OutOfMemory as exc:
                victim = await self._evict_one(spec, priority)
                if victim is not None:
                    log.info("%s did not fit; unloaded %s to make room", spec.name, victim)
                    continue
                if time.monotonic() < deadline and self._waitable(spec):
                    log.info("%s did not fit; waiting for busy models to finish", spec.name)
                    await asyncio.sleep(0.5)
                    continue
                self.stats.load(spec.name, time.monotonic() - started, ok=False, error=str(exc)[:300])
                raise
            except Exception as exc:
                self.stats.load(spec.name, time.monotonic() - started, ok=False, error=str(exc)[:300])
                raise

    def _waitable(self, spec: ModelSpec) -> bool:
        """Something on these GPUs that will become evictable (busy or too new)."""
        wanted = set(devices_of(spec.device))
        return any(
            not r.pinned and (r.gpus & wanted) for r in self.residents([], exclude=spec.name)
        )

    async def _evict_one(self, spec: ModelSpec, priority: str) -> str | None:
        """After an out-of-memory load: unload the lowest-score model on the
        GPUs it needs. None if nothing can go."""
        wanted = devices_of(spec.device)
        need = {d: 1 << 60 for d in wanted}
        choice = choose_victims(need, {}, self.residents([], exclude=spec.name), time.time(),
                                priority=priority, min_residency=self.settings.scheduler.min_residency)
        for victim in choice.victims:
            if await self.unload(victim, f"evicted for {spec.name}"):
                return victim
        return None

    @contextlib.asynccontextmanager
    async def use(self, raw_name: str, keep_alive=None, priority: str | None = None,
                  session: Session | None = None) -> AsyncIterator[Lease]:
        """Yield a loaded model once a slot is free; load it first if needed.

        ``keep_alive`` from the request wins; otherwise the model's setting.
        ``priority`` orders the wait for a load and for a slot. With a
        ``session`` (chat models), the lease names the slot to send it to.
        """
        model = self.store.get(raw_name)
        key = model.name.display
        ms = self.model_settings(model)
        info = current_request.get()
        if priority is None:
            priority = classify(
                self.settings.priority_rules, header=info.header if info else None,
                client=info.client if info else "", addr=info.addr if info else "",
                user_agent=info.user_agent if info else "", model=key, model_priority=ms.priority,
                default=self.settings.default_priority,
            )
        if info is not None:
            info.priority = priority
        ka = -1.0 if ms.pin else parse_keep_alive(keep_alive, self.default_keep_alive(model))
        since = time.time()
        self.activity[key].hit(since, priority)
        ticket = (since, priority)
        self._pending[key].append(ticket)
        gate = self.gate(key)
        try:
            async with self._locks[key]:
                loaded = await self._ensure_loaded(model, priority)
                loaded.waiting += 1
                loaded.keep_alive = ka
            try:
                await gate.acquire(priority)
            finally:
                loaded.waiting -= 1
        finally:
            self._pending[key].remove(ticket)
        loaded.inflight += 1
        wait_s = time.time() - since
        if info is not None:
            info.wait_s = wait_s
        lease = Lease(loaded, priority, wait_s)
        try:
            if session is not None and loaded.slots:
                lease.slot, lease.restored = await self._claim_slot(key, loaded, session)
                if info is not None:
                    info.session, info.slot, info.restored = session.key, lease.slot, lease.restored
            yield lease
        finally:
            if lease.slot is not None:
                state = loaded.slots[lease.slot]
                state.busy, state.used_at = False, time.time()
                state.tokens = lease.tokens if lease.tokens >= 0 else -1
            loaded.inflight -= 1
            loaded.last_used = time.time()
            gate.release()
            if loaded.keep_alive == 0 and loaded.inflight == 0:
                await self.unload(key, "keep_alive 0")

    # ── slots (session affinity) ─────────────────────────────────────────
    @staticmethod
    def _pick_slot(slots: list[SlotState], session: Session, parked: bool) -> int:
        """The idle slot for this conversation: its own; else one that holds
        nothing; else (new conversations) one with the same system prompt,
        whose prefix it can reuse; else the one used longest ago."""
        idle = [i for i, s in enumerate(slots) if not s.busy]
        own = [i for i in idle if slots[i].owner == session.key]
        if own:
            return max(own, key=lambda i: slots[i].used_at)
        if not parked:
            # A cache restored at load whose conversation is not known yet
            # (parked by an older version): likely this one.
            unknown = [i for i in idle if not slots[i].owner and slots[i].tokens != 0]
            if unknown:
                return unknown[0]
        empty = [i for i in idle if slots[i].tokens == 0]
        if empty:
            return empty[0]
        if not parked and session.prefix:
            same = [i for i in idle if slots[i].prefix == session.prefix]
            if same:
                return min(same, key=lambda i: slots[i].used_at)
        return min(idle, key=lambda i: slots[i].used_at)

    async def _slot_tokens(self, loaded: Loaded) -> None:
        """Ask the engine what each slot holds."""
        try:
            for s in await loaded.engine.slots():
                i = int(s["id"])
                if i < len(loaded.slots):
                    decoded = sum(int(t.get("n_decoded") or 0) for t in s.get("next_token") or [])
                    loaded.slots[i].tokens = int(s.get("n_prompt_tokens") or 0) + decoded
        except Exception as exc:
            log.warning("%s: cannot read slots: %s", loaded.spec.name, exc)

    async def _park_out(self, key: str, loaded: Loaded, i: int) -> None:
        """Save slot ``i``'s cache under its conversation (if worth it)."""
        state = loaded.slots[i]
        sch = self.settings.scheduler
        if (loaded.spec.slot_dir is None or not state.owner or state.tokens == 0
                or 0 < state.tokens < sch.park_min_tokens):
            return
        ps = await self.parking.park_slot(key, loaded.spec.fingerprint(self._engine_id()), loaded.engine, i,
                                          state.owner)
        if ps is not None:
            loaded.parks += 1
            log.info("%s: parked slot %d (%d tokens) for another conversation", key, i, ps.tokens)

    async def _claim_slot(self, key: str, loaded: Loaded, session: Session) -> tuple[int, int]:
        """Pick, prepare and hold a slot for ``session``: (slot, tokens restored)."""
        fp = loaded.spec.fingerprint(self._engine_id())
        parked = self.parking.get(key, session.key) if loaded.spec.slot_dir is not None else None
        slots = loaded.slots
        i = self._pick_slot(slots, session, parked is not None)
        state = slots[i]
        state.busy = True
        try:
            switching = state.owner != session.key
            if switching and state.tokens < 0:
                await self._slot_tokens(loaded)
            if switching and state.tokens:
                await self._park_out(key, loaded, i)
            # The shared KV pool must hold this request beside the others.
            need = max(session.need_tokens, (parked.tokens + session.reserve) if parked else 0)
            others = [j for j in range(len(slots)) if j != i]
            if any(slots[j].tokens < 0 for j in others) or \
                    sum(slots[j].tokens for j in others) + need > loaded.spec.ctx_size:
                await self._slot_tokens(loaded)
            spare = loaded.spec.ctx_size - need - sum(max(0, slots[j].tokens) for j in others)
            for j in sorted((j for j in others if not slots[j].busy and slots[j].tokens),
                            key=lambda j: slots[j].used_at):
                if spare >= 0:
                    break
                await self._park_out(key, loaded, j)
                try:
                    await loaded.engine.erase_slot(j)
                except Exception as exc:
                    log.warning("%s: erasing slot %d failed: %s", key, j, exc)
                    continue
                spare += slots[j].tokens
                slots[j].owner, slots[j].prefix, slots[j].tokens = "", "", 0
            restored = 0
            if parked is not None and switching:
                restored = await self.parking.restore_session(key, fp, loaded.engine, session.key, i)
                if restored:
                    loaded.restores += 1
                    state.tokens = restored
                    log.info("%s: restored %d tokens of a parked conversation into slot %d", key, restored, i)
            state.owner, state.prefix = session.key, session.prefix
            return i, restored
        except BaseException:
            state.busy = False
            raise

    def slot_info(self, loaded: Loaded) -> list[dict]:
        return [{"id": i, "session": s.owner, "busy": s.busy, "tokens": s.tokens, "used_at": s.used_at}
                for i, s in enumerate(loaded.slots)]

    async def load(self, raw_name: str, priority: str = "interactive") -> Loaded:
        """Load without a request (admin, pins): stays for the model's keep_alive."""
        model = self.store.get(raw_name)
        async with self._locks[model.name.display]:
            loaded = await self._ensure_loaded(model, priority)
            loaded.keep_alive = self.default_keep_alive(model)
            loaded.last_used = time.time()
            return loaded

    def pending_restart(self, loaded: Loaded) -> bool:
        """Settings changed since it loaded: the new ones apply on reload."""
        try:
            spec = self.spec(loaded.model)
            if loaded.auto_placed:
                spec = replace(spec, device=loaded.spec.device)
            return spec != loaded.spec
        except Exception:
            return False

    async def reload(self, key: str, *, timeout: float = 120.0) -> bool:
        """Restart a loaded model with current settings once it is idle."""
        deadline = time.monotonic() + timeout
        while True:
            loaded = self._loaded.get(key)
            if loaded is None:
                return False
            if loaded.inflight == 0 and await self.unload(key, "reload"):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"{key} still busy after {timeout:.0f}s")
            await asyncio.sleep(0.2)
        await self.load(key)
        return True

    async def unload(self, key: str, reason: str = "admin") -> bool:
        """Stop a model's engine, parking its prompt caches first. False if it
        is not loaded or has requests running or waiting."""
        async with self._locks[key]:
            loaded = self._loaded.get(key)
            if loaded is None or loaded.inflight > 0 or loaded.waiting > 0:
                return False
            del self._loaded[key]
            self.unloading.add(key)
            try:
                log.info("unloading %s (%s)", key, reason)
                if loaded.spec.slot_dir is not None and loaded.engine.alive:
                    owners = {i: s.owner for i, s in enumerate(loaded.slots) if s.owner}
                    try:
                        await asyncio.wait_for(
                            self.parking.park(key, loaded.spec.fingerprint(self._engine_id()), loaded.engine,
                                              owners, self.settings.scheduler.park_min_tokens), 60)
                    except Exception as exc:
                        log.warning("parking %s failed: %s", key, exc)
                await loaded.engine.stop()
            finally:
                self.unloading.discard(key)
        self.unloaded_at[key] = time.time()
        self.stats.unload(key, reason)
        return True

    # ── background upkeep ────────────────────────────────────────────────
    async def _load_pins(self) -> None:
        for model in self.store.list():
            if self.pinned(model) and model.name.display not in self._loaded:
                await self._load_pin(model.name.display)

    async def _load_pin(self, key: str) -> None:
        self._pin_tried[key] = time.time()
        try:
            await self.load(key, priority="interactive")
        except Exception as exc:
            log.warning("pinned model %s did not load: %s", key, exc)

    def warm_models(self) -> list[str]:
        """Unloaded but still in cool-down (recently unloaded, or caches parked)."""
        now = time.time()
        names = {k for k, at in self.unloaded_at.items() if now - at <= self.settings.scheduler.cooldown}
        names |= set(self.parking.entries)
        return sorted(n for n in names if n not in self._loaded)

    def temperature(self, key: str) -> str:
        if key in self._loaded:
            return "hot"
        return "warm" if key in self.warm_models() else "cold"

    async def _cooldown_tick(self) -> None:
        sch = self.settings.scheduler
        await asyncio.to_thread(self.parking.sweep, sch.cooldown, sch.park_ram_bytes)
        for key in list(self.unloaded_at):
            if time.time() - self.unloaded_at[key] > sch.cooldown:
                del self.unloaded_at[key]
        warm_list = self.warm_models()
        for key in [*self._loaded, *warm_list]:
            try:
                model = self.store.get(key)
            except Exception:
                continue
            self.residency[key] = await asyncio.to_thread(self._residency, model)
        # Keep the weights of the most recently unloaded models in page cache.
        ram = await asyncio.to_thread(ram_status)
        available = ram.get("available", 0)
        budget = sch.page_cache_bytes
        for key in sorted(warm_list, key=lambda k: -self.unloaded_at.get(k, 0)):
            try:
                model = self.store.get(key)
            except Exception:
                continue
            size = sum(self._file_size(p) for p in self.weight_files(model))
            if size > budget:
                break
            budget -= size
            res = self.residency.get(key) or 0.0
            missing = size * (1 - res)
            if res < 0.9 and available - missing > sch.ram_reserve_bytes:
                log.info("warming %s back into page cache (%.0f%% cached)", key, 100 * res)
                for path in self.weight_files(model):
                    await asyncio.to_thread(warm, path)
                available -= missing

    def _residency(self, model: Model) -> float:
        total = cached = 0.0
        for path in self.weight_files(model):
            size = self._file_size(path)
            frac = resident_fraction(path)
            total += size
            cached += size * (frac or 0.0)
        return round(cached / total, 3) if total else 0.0

    async def _reap_loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(5)
            tick += 1
            now = time.time()
            for key, loaded in list(self._loaded.items()):
                pinned = self.pinned(loaded.model)
                expires = loaded.expires_at
                if not loaded.engine.alive:
                    await self.unload(key, "engine exited")
                elif not pinned and loaded.inflight == 0 and expires is not None and expires <= now:
                    await self.unload(key, "idle")
            any_pins = self.settings.completion_defaults.pin or self.settings.embedding_defaults.pin or any(
                m.pin for m in self.settings.models.values())
            for model in self.store.list() if any_pins else []:
                key = model.name.display
                if (key not in self._loaded and key not in self.loading and self.pinned(model)
                        and now - self._pin_tried.get(key, 0) > 60):
                    self._spawn(self._load_pin(key))
            if tick % 6 == 1:
                try:
                    await self._cooldown_tick()
                except Exception:
                    log.exception("cool-down upkeep failed")
