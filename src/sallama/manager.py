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
- Speech (M4b): a speech model may run as several instances, one per
  placement (``stt/parakeet-tdt-0.6b-v3`` on its default GPU, ``…@cpu``,
  ``…@CUDA0``). ``speech_options`` orders the placements for one request by
  the GPU memory it will need (measured per second of audio) and what is
  free now; the caller tries them in order, on to the next on out-of-memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import config_edit, gguf, modules, speech, tuner
from .config import Settings, load_settings, parse_keep_alive, parse_ladder  # noqa: F401 (re-exported)
from .congestion import BREAKER_MAX_COOLDOWN, FAILURES, Breaker, CongestionLog
from .cooldown import Parking, resident_fraction, warm
from .engine import ImageOutOfMemory, LlamaServer, ModelSpec, ModelUnavailable, OutOfMemory
from .gpu import gpu_status, ram_status
from .layout import OFFLOAD_STEP, UPGRADE_SHARE, Layout, cheapest, context_step, layouts
from .learn import LEARN_DAYS, REFUSED, Advice, BusyClock, Learned
from .reqlog import RequestLog, Served
from .scheduler import (
    PriorityGate, Resident, choose_victims, classify, current_request, devices_of, estimate_split,
    estimate_vram, eviction_score, flag, rank, split_ratio,
)
from .sessions import Session, file_name
from .stats import Stats
from .store import Model, Store
from .trial import Samples, Trial
from .watch import Watch

log = logging.getLogger(__name__)

TAU = 600.0  # seconds: request rate and "served recently" fade over this
SAFETY = 256 * 2**20  # per GPU, kept free beyond the estimate (the floor when adaptive)
ESTIMATE_SAMPLES = 20  # recent estimate errors per GPU the adaptive margin looks at
ESTIMATE_WINDOW = 24 * 3600
PREFILL_S_PER_TOKEN = 0.0002  # until measured (learn.py): rebuilding a lost prompt cache (gemma4:26b: 28k tokens ≈ 4.7 s)
DISK_BYTES_S = 2.5e9  # reading weights that left the page cache
SPILL_SHARE = 0.8  # of a card, for a model that spills to RAM anyway
WORK_SAMPLES = 5  # speech: recent (seconds, bytes) kept per model, for each doubling of the length
WORK_MARGIN = 1.25  # speech: on top of what the measurements say
WORK_BOUND_AGE = 7 * 86400  # speech: how long an out-of-memory counts as "needs more than this"


PROBE_WAIT = 10.0  # seconds a half-open probe waits for busy models (at most load_wait)
# Congestion that counts towards moving a model to the CPU (auto-demote).
DEMOTE_REASONS = ("no_room", "oom_retry", "oom_failed", "load_wait_timeout", "thrash", "partial_offload",
                  "cpu_fallback", "substituted")
DEMOTE_WINDOW = 24 * 3600
CPU_RAM_FACTOR = 1.5  # RAM a CPU engine needs, as a multiple of its weights (KV, buffers)


DRAFT_BUFFER = 400 * 2**20  # a draft model's own context and scratch, beyond its weights
# What the image part works in, beyond its weights (measured: 101 + 144 MiB with
# sound for gemma4:e4b, 151 for the 26B ones, 248 for qwen4:35b-a3b).
IMAGE_BUFFER = 256 * 2**20
_SPECIALISED = re.compile(r"medgemma|meditron|medllama|biomistral|\bmed(ical|icine)?\b|clinical|biomed", re.I)
GROW = "larger context"  # why a model is unloaded to grow
NO_ROOM_RETRY = 3600.0  # another slot that did not fit is tried again after this
TUNE_HOUR = 3  # the nightly tuner runs from this hour (local time) on, once a day
TUNE_IDLE = 10 * 60.0  # and only when nobody asked for anything this long
TUNE_DAYS = 28  # of the request log it replays
TUNE_TIMEOUT = 1800.0
TUNE_REST = 14  # days before settings that were undone are tried again
UPGRADE_IDLE = 60.0  # a model partly in RAM moves back to the GPU when idle this long
DRAIN_WAIT = 20.0  # or in steady use: how long new requests wait for the running ones to finish


def hand_offload(args: list[str]) -> int:
    """Layers whose experts the model's own ``extra_args`` keep in RAM."""
    if "--cpu-moe" in args or "-cmoe" in args:
        return 1 << 16
    for name in ("--n-cpu-moe", "-ncmoe"):
        value = flag(args, name)
        if value and value.isdigit():
            return int(value)
    return 0


class NoRoom(OutOfMemory):
    """Internal (M6): the model cannot be loaded now and the ladder has steps
    to try before refusing. ``failed``: a load was tried and failed (already
    counted by the breaker), so it is not tried again."""

    def __init__(self, message: str, *, reason: str, failed: bool = False):
        super().__init__(message)
        self.reason, self.failed = reason, failed
        self.congestion_recorded = True


def keep_work(samples: list[list[float]]) -> list[list[float]]:
    """The latest ``WORK_SAMPLES`` of each length (each doubling), failures
    apart: many short clips must not push out the one long recording."""
    count: dict[tuple, int] = defaultdict(int)
    out = []
    for x in reversed(samples):
        kind = (len(x), int(math.log2(max(1.0, x[0]))))
        count[kind] += 1
        if count[kind] <= WORK_SAMPLES:
            out.append(x)
    return out[::-1]


def fit_work(samples: list[tuple[float, float]], seconds: float) -> float | None:
    """Speech working memory for ``seconds`` of audio. Between measurements:
    from one to the next, never less than a shorter one took. Beyond the
    longest: a fixed part plus so much a second, fitted and raised to cover
    them all, then in proportion (more than the line says, since attention
    grows faster than the audio). One rate for all lengths, as before, took
    the fixed part of the shortest clip for a rate: 12 GB for 5 minutes on
    parakeet."""
    if not samples:
        return None
    before = (0.0, 0.0)
    for s, b in sorted(samples):
        point = (s, max(b, before[1]))
        if seconds <= s:
            if not before[0] or s == before[0]:
                return point[1]
            return before[1] + (point[1] - before[1]) * (seconds - before[0]) / (s - before[0])
        before = point
    n = len(samples)
    mean_s, mean_b = sum(s for s, _ in samples) / n, sum(b for _, b in samples) / n
    spread = sum((s - mean_s) ** 2 for s, _ in samples)
    slope = max(0.0, sum((s - mean_s) * (b - mean_b) for s, b in samples) / spread) if spread else 0.0
    fixed = max(b - slope * s for s, b in samples)  # at or above every measurement
    if fixed < 0:
        fixed, slope = 0.0, max(b / s for s, b in samples)
    longest = max(s for s, _ in samples)
    return (fixed + slope * longest) * seconds / longest


def instance_key(name: str, placement: str | None) -> str:
    """``name`` for the default placement, ``name@cpu`` / ``name@CUDA1`` otherwise."""
    return f"{name}@{placement}" if placement else name


def split_key(key: str) -> tuple[str, str | None]:
    name, sep, placement = key.rpartition("@")
    if sep and (placement == "cpu" or (placement.startswith("CUDA") and placement[4:].isdigit())):
        return name, placement
    return key, None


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
    """What sallama knows of one llama-server slot."""

    owner: str = ""  # session key of the conversation whose cache it holds
    prefix: str = ""  # its system-prompt hash
    busy: bool = False
    used_at: float = 0.0
    tokens: int = 0  # cached tokens; -1 unknown (ask the engine)
    client: str = ""  # who sent its last request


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
    clock: BusyClock = field(default_factory=BusyClock)
    # Speech (M6): GPU memory per GPU with no request running (measured a
    # second after load), and working memory reserved by requests running.
    base_vram: dict[int, int] = field(default_factory=dict)
    work_reserved: dict[int, int] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """``self.spec.name``: the model name, plus ``@placement`` for an extra speech instance."""
        return self.spec.name

    @property
    def extra_instance(self) -> bool:
        return self.spec.name != self.model.name.display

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
        self.routed_from: str | None = None  # the model asked for, when a ladder step served it elsewhere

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
        ram_reader: Callable[[], dict] | None = None,
    ):
        self.settings = settings
        self.store = store
        self._engine_factory = engine_factory or self._default_engine
        self._gpu_reader = gpu_reader or gpu_status
        self._ram_reader = ram_reader or ram_status
        self._loaded: dict[str, Loaded] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._gates: dict[str, PriorityGate] = {}
        self._load_gate = PriorityGate(1)
        self._pending: dict[str, list[tuple[float, str]]] = defaultdict(list)
        self._meta: dict[str, dict] = {}
        self._tensors: dict[str, gguf.Tensors] = {}
        # Contexts grown on demand (M7), until the model unloads; and models
        # being emptied to grow (new requests wait for the event).
        self.ctx_want: dict[str, int] = {}
        self._growing: dict[str, asyncio.Event] = {}
        self._drain_failed: dict[str, float] = {}  # when a busy model could not be reloaded between requests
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
        # What the server learns from (M8); written from start() on.
        self.reqlog = RequestLog(settings.home / "requests.db", settings.scheduler.request_log_days)
        self.learned = Learned()  # from the request log and what follows (learn.py)
        self.tuned: dict[str, tuple[int, int]] = {}  # model -> (slots, context) set by self_tune
        self._advised: set[tuple[str, int]] = set()  # logged once
        self._on_trial: set[str] = set()  # models whose last change is not judged yet
        # The nightly tuner (tuner.py): its last report, kept over restarts.
        self._tuner_path = settings.home / "tuner.json"
        self.tuner_report: dict = {}
        self._tuning = False
        self.watch = Watch(settings, store, self)  # better models (M9)
        self.samples = Samples(settings.home / "samples.jsonl")
        self.trial = Trial(settings, store, self, self.samples)
        self.stats.sink = self._log_event
        self.parking.observer = self.reqlog
        self._measured_path = settings.home / "measured.json"
        self.measured: dict[str, dict[int, int]] = self._read_measured()
        self._work_path = settings.home / "speech-work.json"
        self.work: dict[str, list[list[float]]] = self._read_work()
        # Speech placement events since start (metrics): runs on the CPU
        # instead of a GPU, retries after out-of-memory, split transcriptions.
        self.speech_counters: dict[str, int] = defaultdict(int)
        # Memory congestion (M6): events, the last placement decision per
        # instance (what it needed and what was free), and who evicted whom.
        self.congestion = CongestionLog(settings.home / "congestion", settings.scheduler.congestion_log_days)
        self._decision: dict[str, dict] = {}
        self._evicted_for: dict[str, tuple[str, float]] = {}
        self.breakers: dict[str, Breaker] = {}
        # Ladder steps other than "refuse", by name (phases 4 and 5 add
        # "substitute" and "cpu"): async (model, priority, placement, reason)
        # -> (model name, placement) to serve the request instead, or None.
        self.fallbacks: dict[str, Callable] = {"substitute": self._substitute, "cpu": self._cpu_step}
        # Whether a step can apply to a model at all (configured for it), so
        # models without one keep the full load_wait.
        self.step_applies: dict[str, Callable[[Model], bool]] = {
            "substitute": self._may_substitute, "cpu": self._may_run_on_cpu}
        self._demote_noted: set[str] = set()  # suggested (logged) or being applied

    def _default_engine(self, spec: ModelSpec):
        if spec.kind in speech.FAMILIES:
            return speech.SpeechWorker(spec, self.settings, self.settings.logs_dir)
        if spec.backend:
            return modules.engine_for(spec, self.settings)
        return LlamaServer(spec, self.settings.engine, self.settings.logs_dir)

    # ── metadata ─────────────────────────────────────────────────────────
    def metadata(self, model: Model) -> dict:
        """GGUF metadata of the model's weights, cached by digest."""
        if speech.is_speech(model):
            return {}
        if modules.is_module(model):
            return modules.metadata(self.store, model)
        path = self.store.weights_path(model)  # named by digest, so a stable key
        key = str(path)
        if key not in self._meta:
            self._meta[key] = gguf.read_metadata(path)
        return self._meta[key]

    def tensors(self, model: Model) -> gguf.Tensors:
        """Where the weights are (experts per layer, ...), cached by digest."""
        if speech.is_speech(model) or modules.is_module(model):
            return gguf.Tensors()
        path = self.store.weights_path(model)
        if str(path) not in self._tensors:
            try:
                self._tensors[str(path)] = gguf.read_tensors(path)
            except (OSError, ValueError) as exc:
                log.warning("%s: cannot read its tensors: %s", model.name.display, exc)
                self._tensors[str(path)] = gguf.Tensors()
        return self._tensors[str(path)]

    def kind(self, model: Model) -> str:
        """embedding, completion, or a speech family (stt, tts, diarize, voiceprint)."""
        if speech.is_speech(model):
            return speech.family(self.store, model)
        return "embedding" if gguf.is_embedding_model(self.metadata(model)) else "completion"

    def model_settings(self, model: Model):
        return self.settings.model_settings(model.name.display, self.kind(model))

    def pinned(self, model: Model) -> bool:
        try:
            return bool(self.model_settings(model).pin)
        except Exception:
            return False

    def is_pinned(self, loaded: Loaded) -> bool:
        """Pins hold the default instance; extra speech instances come and go."""
        return not loaded.extra_instance and self.pinned(loaded.model)

    def _engine_id(self) -> str:
        return os.path.realpath(self.settings.engine.llama_server)

    def spec(self, model: Model) -> ModelSpec:
        kind = self.kind(model)
        if kind in speech.FAMILIES:
            return speech.spec_for(self.store, model, self.settings.model_settings(model.name.display, kind))
        if modules.is_module(model):
            return modules.spec_for(self.store, model, self.settings.model_settings(model.name.display, kind),
                                    self.settings.models.get(model.name.display))
        meta = self.metadata(model)
        ms = self.settings.model_settings(model.name.display, kind)
        trained = int(gguf.arch_value(meta, "context_length") or 0) or 4096
        ctx = min(ms.ctx_size or trained, trained)
        own = self.settings.models.get(model.name.display)
        device = ms.device
        if kind != "embedding" and not (own and own.device) and model.size > self.settings.single_gpu_max_bytes:
            device = self.settings.big_model_device
        parallel = ms.parallel or 1
        if kind == "completion" and self._tunable(model):
            slots, tuned_ctx = self.tuned.get(model.name.display, (0, 0))
            if slots > parallel:
                parallel, ctx = slots, max(ctx, min(tuned_ctx, trained))
        spec = ModelSpec(
            name=model.name.display,
            kind=kind,
            weights=self.store.weights_path(model),
            ctx_size=ctx,
            parallel=parallel,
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
        if isinstance(ms.offload, int) and not hand_offload(spec.extra_args):
            spec.cpu_moe = min(ms.offload, len(self.tensors(model).experts))
        return spec

    def context_window(self, model: Model) -> int:
        """Longest request the model takes as served (loaded, or as it would load)."""
        loaded = self._loaded.get(model.name.display)
        return (loaded.spec if loaded is not None else self.spec(model)).ctx_per_slot

    def weight_files(self, model: Model) -> list[Path]:
        if speech.is_speech(model):
            return []  # in the Hugging Face cache, not ours to warm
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
        return f"{spec.name}|{spec.memory_id(self._engine_id())}|{spec.device or 'all'}"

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

    def estimate(self, model: Model, spec: ModelSpec, gpus: list[dict], *, cap: bool = True) -> dict[int, int]:
        """Bytes per GPU index: measured at an earlier load if possible.
        ``cap`` False: what it really needs, even beyond what a card has."""
        key = self._measure_key(spec)
        growth = modules.vram_growth(self.store, model, spec.ctx_size) if modules.is_module(model) else 0
        measured = self.measured.get(key)
        if measured:
            return {d: b + growth for d, b in measured.items()}
        if (spec.device or "").lower() == "cpu":
            return {}  # no GPU memory at all (no CUDA context either)
        if spec.kind in speech.FAMILIES:
            return {d: speech.vram_guess(self.store, model) for d in devices_of(spec.device, len(gpus) or 2)}
        if spec.backend:
            return {d: modules.vram_guess(self.store, model, spec.ctx_size) + growth
                    for d in devices_of(spec.device, len(gpus) or 2)}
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
        projector = None if spec.image_cpu else spec.projector
        extras = sum(self._file_size(p) for p in (projector, spec.draft) if p) + (IMAGE_BUFFER if projector else 0)
        try:
            meta = self.metadata(model)
        except Exception:
            meta = {}
        totals = {g["index"]: g["total"] for g in gpus}
        tensors = self.tensors(model)
        layers = spec.cpu_moe or hand_offload(spec.extra_args)
        if spec.split and tensors.layers:
            image = self._file_size(projector) + IMAGE_BUFFER if projector else 0
            return estimate_split(
                meta, layers=tensors.layers, experts=tensors.experts, output=tensors.output, image=image,
                draft=extras - image, ctx=spec.ctx_size, parallel=spec.parallel,
                extra_args=spec.extra_args, devices=devices, split=spec.split, cpu_moe=spec.cpu_moe,
                recurrent=tensors.recurrent)
        need = estimate_vram(
            meta, weights=max(0, self._file_size(spec.weights) - tensors.host - tensors.offloaded(layers)),
            extras=extras + (DRAFT_BUFFER if spec.draft else 0), ctx=spec.ctx_size,
            parallel=spec.parallel, extra_args=spec.extra_args, devices=devices,
            totals=totals, embedding=spec.kind == "embedding", recurrent=tensors.recurrent,
            offloading=bool(spec.cpu_moe),
        )
        if spec.cpu_moe or not cap:
            return need  # all layers on the GPU: nothing spills
        # Larger than the card: llama-server (--fit) takes what is free and
        # spills the rest to RAM. Ask for most of the card, not more than it
        # has (qwen4:35b-a3b: 20 GB per 16 GB card by estimate, 13.5 + 10.7
        # GB real next to the embedder).
        for d, b in need.items():
            if d in totals and b > totals[d] - SAFETY:
                need[d] = int(totals[d] * SPILL_SHARE)
        return need

    async def _measure(self, key: str, engine, spec: ModelSpec, estimated: dict[int, int] | None = None) -> None:
        """Record what the engine really uses per GPU, for the next estimate,
        and how far the estimate it was placed by was off."""
        await asyncio.sleep(1.0)
        pid = getattr(engine, "pid", None)
        if not pid or not engine.alive:
            return
        gpus = await asyncio.to_thread(self._gpu_reader)
        used = {g["index"]: g["pids"][pid] for g in gpus if pid in g.get("pids", {})}
        loaded = self._loaded.get(key)
        if used and loaded is not None and loaded.engine is engine and not loaded.inflight:
            loaded.base_vram = dict(used)
        if used and estimated:
            totals = {g["index"]: g["total"] for g in gpus}
            spill = self._spills(spec, loaded.model, totals) if loaded is not None else False
            self.congestion.add(key, "estimate", device=spec.device or "", need=dict(estimated), measured=used,
                                detail="spills to RAM by design" if spill else "")
        if used and loaded is not None and self._squeezed(engine, spec, loaded.model,
                                                          {g["index"]: g["total"] for g in gpus}):
            return  # what was left, not what it needs: planning with it would squeeze it again
        if used:
            self.measured[self._measure_key(spec)] = used
            await asyncio.to_thread(self._write_measured)

    # ── speech: memory for the work itself (M4b) ─────────────────────────
    def _read_work(self) -> dict[str, list[list[float]]]:
        try:
            raw = json.loads(self._work_path.read_text())
            return {str(k): keep_work([[float(x) for x in item] for item in v if len(item) in (2, 3)])
                    for k, v in raw.items()}
        except (OSError, ValueError, TypeError, AttributeError):
            return {}

    def _write_work(self) -> None:
        try:
            self._work_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._work_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.work))
            os.replace(tmp, self._work_path)
        except OSError as exc:
            log.warning("cannot save speech work memory: %s", exc)

    def record_work(self, name: str, seconds: float, work_bytes: int, *, oom: bool = False,
                    device: str = "") -> None:
        """GPU memory one speech request took beyond the weights (peak), for
        ``seconds`` of audio. ``oom``: it ran out of memory, so it needs more
        than ``work_bytes``: a lower bound, kept apart from measurements
        (as [seconds, bytes, when])."""
        if seconds <= 0 or work_bytes <= 0:
            return
        self.reqlog.speech(name, device, seconds, work_bytes, oom)
        samples = self.work.setdefault(name, [])
        if oom:
            samples.append([round(seconds, 2), int(work_bytes), round(time.time())])
        else:
            # Longer audio in less memory: that out-of-memory had another cause.
            samples[:] = [x for x in samples if len(x) == 2 or x[0] > seconds or x[1] < work_bytes]
            samples.append([round(seconds, 2), int(work_bytes)])
        samples[:] = keep_work(samples)
        self._write_work()

    def _drop_impossible_work(self, name: str, gpus: list[dict]) -> None:
        """Measurements larger than any card here are not measurements: before
        2026-12-24 an out-of-memory was recorded as one, growing each time."""
        most = max((g["total"] for g in gpus), default=0)
        samples = self.work.get(name)
        if most and samples and any(len(x) == 2 and x[1] > most for x in samples):
            samples[:] = [x for x in samples if len(x) == 3 or x[1] <= most]
            self._write_work()

    def work_need(self, name: str, seconds: float) -> int | None:
        """Bytes a request of ``seconds`` will need on the GPU beyond the
        weights. None before any measurement (or failure as short as this)."""
        samples = self.work.get(name)
        if not samples or seconds <= 0:
            return None
        since = time.time() - WORK_BOUND_AGE
        floor = max((x[1] + 1 for x in samples if len(x) == 3 and x[0] <= seconds and x[2] >= since), default=0)
        need = fit_work([(x[0], x[1]) for x in samples if len(x) == 2], seconds)
        if need is None:
            return int(floor) or None
        return int(max(need * WORK_MARGIN, floor))

    def speech_device_of(self, model: Model) -> str | None:
        """Where the default instance runs (or would run)."""
        loaded = self._loaded.get(model.name.display)
        return loaded.spec.device if loaded is not None else self.spec(model).device

    async def speech_options(self, model: Model, seconds: float, requested: str = "auto",
                             priority: str = "speech", only_fitting: bool = False) -> list[str | None]:
        """Placements to try for one speech request, best first: None is the
        default instance, else "cpu" / "CUDA<n>".

        ``requested``: "cpu" or "CUDA<n>" is the only option; "gpu" keeps to
        GPUs; "auto" adds the CPU last when ``speech.cpu_fallback`` is on.
        GPUs where the work fits in free memory now come first (the default
        GPU before others); then the default GPU after unloading lower-class
        models that are in the way; then the other GPUs anyway.
        ``only_fitting``: just the GPUs where it fits now, unloading nothing
        (extra workers for a split transcription).
        """
        name = model.name.display
        if requested not in ("auto", "gpu"):
            return [self._instance_placement(model, requested)]
        cpu_ok = requested == "auto" and self.settings.speech.cpu_fallback
        default_dev = self.speech_device_of(model)
        default_is_cpu = (default_dev or "").lower() == "cpu"
        gpus = await asyncio.to_thread(self._gpu_reader)
        indices = [g["index"] for g in gpus] or [0, 1]
        order = devices_of(None if default_is_cpu else default_dev, len(indices))[:1]
        order += [i for i in indices if i not in order]

        def placement_of(i: int) -> str | None:
            return self._instance_placement(model, f"CUDA{i}")

        self._drop_impossible_work(name, gpus)
        tail = [None] if default_is_cpu and cpu_ok else (["cpu"] if cpu_ok else [])
        need = self.work_need(name, seconds)
        if only_fitting:
            need = need or 0
        if need is None or not gpus:
            return [placement_of(i) for i in order] + tail
        free, _ = self.free_for_decision(gpus)
        fits, rest = [], []
        for i in order:
            placement = placement_of(i)
            loaded = self._loaded.get(instance_key(name, placement))
            weights = 0
            if loaded is None:
                weights = self.estimate(model, self.instance_spec(model, f"CUDA{i}"), gpus).get(i, 0)
            (fits if free.get(i, 0) >= need + weights else rest).append((i, placement, weights))
        options: list[str | None] = [p for _, p, _ in fits]
        if only_fitting:
            return options
        # No GPU has room: unload what is in the way on the best one, if allowed.
        for i, placement, weights in ([] if fits else rest[:1]):
            residents = self.residents(gpus, exclude=instance_key(name, placement))
            choice = choose_victims({i: need + weights}, free, residents, time.time(), priority=priority,
                                    min_residency=self.settings.scheduler.min_residency)
            if choice.enough:
                for victim in choice.victims:
                    log.info("unloading %s: %s needs %.1f GB on GPU %d for %.0f s of audio",
                             victim, name, need / 1e9, i, seconds)
                    await self.unload(victim, f"evicted for {name}")
                options.append(placement)
        if not options and cpu_ok:
            log.info("%s: %.0f s of audio needs %.1f GB, no GPU has it free; running on the CPU",
                     name, seconds, need / 1e9)
        options += tail
        options += [p for _, p, _ in rest if p not in options]
        return list(dict.fromkeys(options))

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
        prompt = self.stats.max_prompt(key)
        reprocess = prompt * PREFILL_S_PER_TOKEN
        if self.settings.scheduler.self_tune != "off":
            measured = self.learned.speeds.read_seconds(self._layout(key, loaded), prompt)
            reprocess = reprocess if measured is None else measured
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
                reload_seconds=self.reload_seconds(key, item), pinned=self.is_pinned(item),
                busy=bool(item.inflight or item.waiting or self._locks[key].locked() or key in self.unloading),
            ))
        return out

    def score(self, key: str, gpus: list[dict]) -> float | None:
        for r in self.residents(gpus):
            if r.name == key:
                return round(eviction_score(r, time.time()), 2)
        return None

    # ── lifecycle ────────────────────────────────────────────────────────
    def _layout(self, key: str, loaded: Loaded) -> tuple:
        """What speed depends on (as in the request log)."""
        return key, loaded.spec.device or "", loaded.spec.cpu_moe

    def _log_event(self, event) -> None:
        info = current_request.get()
        try:
            served = info.served if info is not None else None
            if event.kind == "request" and served is not None and served.clock is not None:
                served.busy_avg = served.clock.average(event.gen_ms / 1000)
            self.reqlog.event(event, info)
            keep = self.settings.watch.samples
            if keep and event.kind == "request" and event.ok and info is not None and info.client != tuner.OURS \
                    and (info.needs or {}).get("body"):
                self._spawn(asyncio.to_thread(self.samples.add, event.model, info.needs["body"], keep))
            if event.kind == "request" and event.ok and served is not None:
                self.learned.request((served.key, served.device, served.cpu_moe), event.prompt_tokens,
                                     event.cached_tokens, event.prompt_ms, event.gen_tokens, event.gen_ms,
                                     event.restored, served.busy_avg, served.slot_wait_s, event.at)
        except Exception:  # never the request's problem
            log.exception("request log: event lost")

    def start(self) -> None:
        if self._reaper is None:
            self.reqlog.open()
            self.learned.parks.keep_s = self.settings.scheduler.cooldown
            now = time.time()
            changes = self.reqlog.changes()
            self.learned.replay(*self.reqlog.history(now - LEARN_DAYS * 86400), now,
                                [(c["at"], c["model"], c["before"], c["slots"], c["outcome"]) for c in changes])
            for c in changes:  # the last one of each model stands
                undone = c["outcome"] == "undone"
                self.tuned[c["model"]] = (c["before"] if undone else c["slots"], c["ctx"] or 0)
                (self._on_trial.discard if c["outcome"] else self._on_trial.add)(c["model"])
            self._recall_knobs()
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
        await asyncio.to_thread(self.reqlog.close)

    def running(self) -> list[Loaded]:
        return [l for l in self._loaded.values() if l.engine.alive]

    def default_keep_alive(self, model: Model, extra: bool = False) -> float:
        """``extra``: for an instance on another placement (``name@cpu``). A
        pin holds the default instance only (``is_pinned``), so extra ones
        unload when idle."""
        ms = self.model_settings(model)
        if ms.pin and not extra:
            return -1.0
        return ms.keep_alive if ms.keep_alive is not None else self.settings.keep_alive

    def gate(self, key: str) -> PriorityGate:
        if key not in self._gates:
            self._gates[key] = PriorityGate(1)
        return self._gates[key]

    def queue(self, key: str) -> list[tuple[float, str]]:
        """(since, class) of requests waiting for this model: to load or for a slot."""
        return list(self._pending.get(key, []))

    def instance_spec(self, model: Model, placement: str | None) -> ModelSpec:
        spec = self.spec(model)
        if placement:
            spec = replace(spec, name=instance_key(spec.name, placement), device=placement)
        return spec

    async def _ensure_loaded(self, model: Model, priority: str, placement: str | None = None, *,
                             fallbacks: bool = False) -> Loaded:
        """Caller holds the instance's lock. ``fallbacks``: the caller can step
        down the ladder, so give up early (``NoRoom``) instead of waiting
        ``load_wait`` when the model does not fit."""
        key = instance_key(model.name.display, placement)
        loaded = self._loaded.get(key)
        if loaded is not None and loaded.engine.alive:
            return loaded
        if loaded is not None:  # engine died
            del self._loaded[key]
            self.stats.unload(key, "engine exited")
        spec = self.instance_spec(model, placement)
        base_ctx = spec.ctx_size
        if self.ctx_want.get(key, 0) > base_ctx:
            spec = replace(spec, ctx_size=self.ctx_want[key])
        probe = self._breaker_gate(key, priority)
        steps = fallbacks and bool(self.steps_before_refuse(model))
        sch = self.settings.scheduler
        wait = min(sch.load_wait, PROBE_WAIT) if probe else sch.substitute_after if steps else sch.load_wait
        self.loading.add(key)
        try:
            await self._load_gate.acquire(priority)
            try:
                spec, auto = await self._make_room(model, spec, priority, fixed=placement is not None,
                                                   early=steps)
                engine = await self._start(spec, priority, wait=wait, fallbacks=steps,
                                           model=None if placement else model)
                started = getattr(engine, "spec", spec)
                if started != spec:  # it did not fit as planned, and moved more to RAM
                    spec, auto = started, True
            finally:
                self._load_gate.release()
        except NoRoom:
            raise
        except OutOfMemory as exc:
            self.ctx_want.pop(key, None)
            self._breaker_failure(key, priority, getattr(exc, "congestion_reason", "oom_failed"), str(exc))
            if steps:
                raise NoRoom(str(exc), reason=getattr(exc, "congestion_reason", "oom_failed"), failed=True) from exc
            raise self._unavailable(key, str(exc), getattr(exc, "congestion_reason", "oom_failed")) from exc
        finally:
            self.loading.discard(key)
            if probe:
                self._breaker_probe_done(key)
        self._breaker_success(key)
        self.stats.load(key, engine.load_seconds)
        self._check_offload(key, engine, spec, model)
        restored, owners = 0, {}
        if spec.slot_dir is not None:
            try:
                restored, owners = await self.parking.restore(
                    key, spec.fingerprint(self._engine_id()), engine, spec.parallel, spec.ctx_size)
            except Exception as exc:
                log.warning("restoring parked cache of %s failed: %s", key, exc)
        slots = []
        if spec.own_slots:
            slots = [SlotState() for _ in range(spec.parallel)]
            for i in owners:
                if i < len(slots):
                    slots[i].owner, slots[i].tokens = owners[i], -1
        loaded = Loaded(model, spec, engine, self.default_keep_alive(model, placement is not None), time.time(),
                        auto_placed=auto, restored_tokens=restored, slots=slots)
        if modules.is_module(model):  # it grows with long prompts: keep that free
            loaded.work_reserved = {d: modules.vram_growth(self.store, model, spec.ctx_size)
                                    for d in devices_of(spec.device)}
        self._loaded[key] = loaded
        if spec.ctx_size > base_ctx:
            self.congestion_event(key, "ctx_grown", device=spec.device or "",
                                  detail=f"context {base_ctx} -> {spec.ctx_size}; {restored} tokens of cache kept")
        if spec.cpu_moe and auto:
            self.congestion_event(key, "offloaded", **self._decided(key),
                                  detail=f"experts of {spec.cpu_moe} layers in RAM "
                                         f"({self.offloaded_bytes(loaded) / 1e9:.1f} GB)")
        self.gate(key).set_capacity(spec.parallel)
        self.unloaded_at.pop(key, None)
        self._spawn(self._measure(key, engine, spec, (self._decision.get(key) or {}).get("need")))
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

    # ── congestion (M6) ──────────────────────────────────────────────────
    def congestion_event(self, model: str, reason: str, **fields):
        """Record a congestion event; priority and client come from the
        request being served, if any."""
        info = current_request.get()
        if info is not None:
            fields.setdefault("priority", info.priority)
            fields.setdefault("client", info.label)
        event = self.congestion.add(model, reason, **fields)
        if reason in DEMOTE_REASONS:
            self._consider_demote(split_key(model)[0])
        return event

    def _other_vram(self, gpus: list[dict]) -> dict[int, int]:
        """Per GPU: memory held by processes sallama did not start."""
        ours = {getattr(item.engine, "pid", None) for item in self._loaded.values()} - {None}
        return {g["index"]: max(0, g["used"] - sum(b for p, b in g.get("pids", {}).items() if p in ours))
                for g in gpus}

    def _decided(self, key: str) -> dict:
        """Fields of the last placement decision for ``key``, for an event."""
        d = self._decision.get(key) or {}
        return {k: d[k] for k in ("device", "need", "free", "other", "reserved", "blocked") if d.get(k)}

    async def _evict_for(self, victim: str, key: str) -> bool:
        """Unload ``victim`` to make room for ``key``; record it, and a
        thrash when ``key`` was itself unloaded for ``victim`` recently."""
        if not await self.unload(victim, f"evicted for {key}"):
            return False
        now = time.time()
        self.congestion_event(victim, "evicted_for", partner=key)
        prev = self._evicted_for.get(key)
        if prev and prev[0] == victim and now - prev[1] <= self.settings.scheduler.cooldown:
            self.congestion_event(key, "thrash", partner=victim, **self._decided(key),
                                  detail=f"{key} was unloaded for {victim} {now - prev[1]:.0f} s ago")
        self._evicted_for[victim] = (key, now)
        return True

    def _check_offload(self, key: str, engine, spec: ModelSpec, model: Model) -> None:
        """Record a load that put layers in RAM to fit (llama-server --fit),
        unless the model is larger than its cards anyway."""
        layers = self._squeezed(engine, spec, model, (self._decision.get(key) or {}).get("totals") or {})
        if layers is None:
            return
        self.congestion_event(key, "partial_offload", **self._decided(key),
                              detail=f"{layers[0]}/{layers[1]} layers on GPU")

    def _squeezed(self, engine, spec: ModelSpec, model: Model, totals: dict[int, int]) -> tuple[int, int] | None:
        """(layers on the GPU, layers in all) when llama-server put some in
        RAM because memory was short, not by choice or design."""
        if (spec.device or "").lower() == "cpu":
            return None  # on the CPU by choice: no layers on a GPU is the point
        offload = getattr(engine, "offload", None)
        layers = offload() if callable(offload) else None
        if not layers or layers[0] >= layers[1] or self._spills(spec, model, totals):
            return None
        return layers

    def _spills(self, spec: ModelSpec, model: Model, totals: dict[int, int]) -> bool:
        """Weights larger than the cards they go to: llama-server puts the
        rest in RAM by design (not congestion; not an estimate error)."""
        if not totals or spec.backend:
            return False  # a speech worker or a module: on one GPU, whole
        target = devices_of(spec.device, len(totals))
        room = sum(totals.get(d, 0) for d in target) - SAFETY * len(target)
        return (sum(self._file_size(p) for p in self.weight_files(model)) or model.size) >= room

    # ── memory margins (M6 phase 2) ──────────────────────────────────────
    def safety(self, gpu: int) -> int:
        """Bytes kept free on ``gpu`` beyond the estimate. Adaptive: the 90th
        percentile of how much recent estimates were low on that GPU, between
        ``SAFETY`` and ``safety_max_gb``; it falls back as estimates hold."""
        sch = self.settings.scheduler
        if not sch.safety_adaptive:
            return SAFETY
        errors = self.congestion.estimate_errors(gpu, time.time() - ESTIMATE_WINDOW, ESTIMATE_SAMPLES)
        if not errors:
            return SAFETY
        errors.sort()
        p90 = errors[max(0, math.ceil(0.9 * len(errors)) - 1)]
        return int(min(max(SAFETY, sch.safety_max_bytes), max(SAFETY, p90)))

    def safety_margins(self, gpus: list[dict]) -> dict[int, int]:
        return {g["index"]: self.safety(g["index"]) for g in gpus}

    @contextlib.contextmanager
    def reserve_work(self, loaded: Loaded, nbytes: int | None):
        """While a speech request runs, count the working memory it is
        expected to reach as taken on its GPU(s), even before it grows."""
        devs = [] if not nbytes or (loaded.spec.device or "").lower() == "cpu" else devices_of(loaded.spec.device)
        share = (nbytes or 0) // max(1, len(devs))
        for d in devs:
            loaded.work_reserved[d] = loaded.work_reserved.get(d, 0) + share
        try:
            yield
        finally:
            for d in devs:
                left = loaded.work_reserved.get(d, 0) - share
                if left > 0:
                    loaded.work_reserved[d] = left
                else:
                    loaded.work_reserved.pop(d, None)

    def outstanding_work(self, gpus: list[dict], exclude: str | None = None) -> dict[int, int]:
        """Per GPU: working memory reserved by running speech requests that
        has not shown up in nvidia-smi yet (reserved minus what the worker
        grew above its idle size)."""
        out: dict[int, int] = {}
        for key, item in self._loaded.items():
            if key == exclude or not item.work_reserved:
                continue
            pid = getattr(item.engine, "pid", None)
            for g in gpus:
                d = g["index"]
                reserved = item.work_reserved.get(d, 0)
                if not reserved:
                    continue
                used = g.get("pids", {}).get(pid, 0) if pid else 0
                grown = max(0, used - item.base_vram[d]) if d in item.base_vram else 0
                if reserved > grown:
                    out[d] = out.get(d, 0) + reserved - grown
        return out

    def free_for_decision(self, gpus: list[dict], exclude: str | None = None) -> tuple[dict[int, int], dict[int, int]]:
        """(free bytes per GPU after the margin and the outstanding speech
        work, that outstanding work)."""
        reserved = self.outstanding_work(gpus, exclude)
        free = {g["index"]: g["total"] - g["used"] - self.safety(g["index"]) - reserved.get(g["index"], 0)
                for g in gpus}
        return free, reserved

    async def _make_room(self, model: Model, spec: ModelSpec, priority: str,
                         fixed: bool = False, early: bool = False) -> tuple[ModelSpec, bool]:
        """Pick a placement and unload what is in its way (by estimate).
        ``early``: when it does not fit and nothing in the way will free up
        (pinned, or nothing left to unload), raise ``NoRoom`` at once, before
        unloading anything, so the caller steps down the ladder."""
        key = spec.name
        self._decision[key] = {"device": spec.device or "", "at": time.time()}
        if (spec.device or "").lower() == "cpu":
            return spec, False
        gpus = await asyncio.to_thread(self._gpu_reader)
        if not gpus:
            return spec, False  # no GPU readings: rely on the out-of-memory retry
        now = time.time()
        free, reserved = self.free_for_decision(gpus, exclude=key)
        other = self._other_vram(gpus)
        totals = {g["index"]: g["total"] for g in gpus}
        residents = self.residents(gpus, exclude=key)
        first = None
        for option, auto in ([(spec, False)] if fixed else self._placements(model, spec, gpus)):
            need = self.estimate(model, option, gpus)
            choice = choose_victims(need, free, residents, now, priority=priority,
                                    min_residency=self.settings.scheduler.min_residency)
            if not choice.victims and choice.enough:
                if auto:
                    log.info("placing %s on %s: fits there without unloading anything", key, option.device)
                self._decision[key] = {"device": option.device or "", "need": need, "free": free, "other": other,
                                       "reserved": reserved, "totals": totals, "at": now}
                return option, auto
            if first is None:
                first = (option, auto, choice, need)
        option, auto, choice, need = first
        if not fixed and (not choice.enough or self._in_use(choice.victims, residents, now)):
            # Rather than unload a model in use, split this one another way or
            # keep part of it in RAM.
            plan = await self._plan_offload(model, spec, gpus, free, residents, now, priority)
            if plan is not None:
                option, victims, need = plan
                log.info("%s goes to %s", key, self._layout_text(option))
                self._decision[key] = {"device": option.device or "", "need": need, "free": free, "other": other,
                                       "reserved": reserved, "totals": totals, "at": now}
                for victim in victims:
                    log.info("unloading %s (not in use) to make room for %s", victim, key)
                    await self._evict_for(victim, key)
                return option, True
        self._decision[key] = {"device": option.device or "", "need": need, "free": free, "other": other,
                               "reserved": reserved, "totals": totals, "blocked": list(choice.blocked), "at": now}
        if not fixed and (not choice.enough or self._in_use(choice.victims, residents, now)):
            smaller = await self._shrinkable(model, spec, gpus, free, residents)
            if smaller is not None:
                option, auto, victim = smaller
                log.info("unloading %s to make room for %s; it comes back with more experts in RAM", victim, key)
                if await self._evict_for(victim, key):
                    return option, auto
        if early and not choice.enough and not self._freeing_soon(choice.blocked):
            log.info("%s does not fit by estimate and nothing in its way will free up; stepping down", key)
            self.congestion_event(key, "no_room", victims=[], **self._decided(key),
                                  detail="stepping down the ladder")
            raise NoRoom(f"{key} does not fit and nothing in its way will free up", reason="no_room")
        for victim in choice.victims:
            log.info("unloading %s to make room for %s (%s)", victim, key, priority)
            await self._evict_for(victim, key)
        if not choice.enough:
            log.info("%s may not fit by estimate (needs %s GB; in the way but kept: %s); trying anyway",
                     key, {d: round(b / 1e9, 1) for d, b in need.items()}, ", ".join(choice.blocked) or "none")
            self.congestion_event(key, "no_room", victims=list(choice.victims), **self._decided(key))
        return option, auto

    # ── contexts that grow (M7) ──────────────────────────────────────────
    def context_limit(self, model: Model) -> int:
        """The largest context sallama may give a chat model."""
        ms, base = self.model_settings(model), self.spec(model).ctx_size
        trained = int(gguf.arch_value(self.metadata(model), "context_length") or 0) or base
        return max(base, min(trained, ms.ctx_max or self.settings.scheduler.ctx_max))

    async def _context_fits(self, model: Model, ctx: int) -> bool:
        """This context could be loaded once everything unpinned is gone."""
        gpus = await asyncio.to_thread(self._gpu_reader)
        if not gpus:
            return True
        key = model.name.display
        other = self._other_vram(gpus)
        room = {g["index"]: g["total"] - other.get(g["index"], 0) - self.safety(g["index"]) for g in gpus}
        for r in self.residents(gpus, exclude=key):
            if r.pinned:
                for d, b in r.vram.items():
                    room[d] = room.get(d, 0) - b
        spec = replace(self.spec(model), ctx_size=ctx)
        for option, _ in self._placements(model, spec, gpus):
            if all(b <= room.get(d, 0) for d, b in self.estimate(model, option, gpus, cap=False).items()):
                return True
        return await self._least_offload(model, spec, gpus, room) is not None

    async def context_window_max(self, model: Model) -> int:
        """The window a request can get here: what it has, or can grow to."""
        now = self.context_window(model)
        if self.kind(model) != "completion":
            return now
        base, limit = self.spec(model).ctx_size, self.context_limit(model)
        sizes = {context_step(base * 2**i + 1, base, limit) for i in range(12)}
        for ctx in sorted((s for s in sizes if s > now), reverse=True):
            if await self._context_fits(model, ctx):
                return ctx
        return now

    async def _context_needed(self, loaded: Loaded | None, needs: dict, current: int) -> tuple[int, int]:
        """(tokens of the prompt, with room for the reply): counted by the
        engine when that decides whether it fits, else estimated."""
        reply = int(needs.get("reply") or min(4096, current // 8))
        if needs.get("exact"):
            return needs["exact"], needs["exact"] + reply
        text, images = needs.get("text") or "", int(needs.get("image_tokens") or 0)
        tokens = len(text) * 2 // 7  # 3.5 characters a token
        if len(text) // 2 + images + reply > current >= len(text) // 6 + images + reply:
            tokenize = getattr(loaded.engine, "tokenize", None) if loaded is not None and loaded.engine.alive else None
            if tokenize is not None:
                try:
                    tokens = len(await tokenize(text))
                except Exception as exc:
                    log.debug("cannot count tokens: %s", exc)
        return tokens + images, tokens + images + reply

    async def _fit_context(self, model: Model, key: str) -> tuple[str, str | None] | None:
        """Make the context large enough for the current request: note the size
        for the coming load, or empty the loaded engine so that it loads
        again larger. When it cannot, a substitute with a larger window
        (model, placement), or None: the engine answers that it is too long."""
        info = current_request.get()
        if info is None or not (info.needs or info.num_ctx) or self.kind(model) != "completion":
            return None
        while key in self._growing:
            await self._growing[key].wait()
        loaded = self._loaded.get(key)
        base = self.spec(model).ctx_size
        current = loaded.spec.ctx_size if loaded is not None else max(base, self.ctx_want.get(key, 0))
        prompt, need = await self._context_needed(loaded, info.needs, current)
        limit = self.context_limit(model)
        need = max(need, min(info.num_ctx, limit))
        if need <= current:
            return None
        target = context_step(need, base, limit)
        if target <= current and prompt < current:
            return None  # at the limit: it runs, with less room for the reply
        if target <= current or prompt >= target or not await self._context_fits(model, target):
            if prompt < current:
                return None
            self.congestion_event(key, "ctx_refused",
                                  detail=f"needs {need} tokens, has {current}, limit {limit}")
            if self._may_substitute(model) and not info.no_substitute:
                return await self._substitute(model, info.priority, None, "context")
            return None
        while key in self._growing:  # another request may have started while we counted
            await self._growing[key].wait()
        loaded = self._loaded.get(key)
        if loaded is not None and loaded.spec.ctx_size >= target:
            return None
        if loaded is None:
            self.ctx_want[key] = max(target, self.ctx_want.get(key, 0))
            return None
        log.info("%s: a request needs %d tokens; its context grows from %d to %d", key, need, current, target)
        event = self._growing[key] = asyncio.Event()
        try:
            deadline = time.monotonic() + self.settings.scheduler.load_wait
            while self._loaded.get(key) is loaded and not await self.unload(key, GROW):
                if time.monotonic() > deadline:
                    raise ModelUnavailable(f"{key} is busy; its context cannot grow now", reason="ctx_busy")
                await asyncio.sleep(0.1)
            self.ctx_want[key] = target
        finally:
            del self._growing[key]
            event.set()
        return None

    # ── experts in RAM (M7) ──────────────────────────────────────────────
    def _in_use(self, names: list[str], residents: list[Resident], now: float) -> bool:
        protect = self.settings.scheduler.offload_protect
        return any(r.name in names and now - r.last_used < protect for r in residents)

    def may_offload(self, model: Model) -> bool:
        """sallama may choose how many of this model's experts go to RAM."""
        try:
            ms = self.model_settings(model)
            return (self.kind(model) == "completion" and (ms.offload or self.settings.scheduler.offload) == "auto"
                    and bool(self.tensors(model).experts) and not hand_offload(ms.extra_args)
                    and "," not in (self._own_device(model) or "")
                    and (self._own_device(model) or "").lower() != "cpu")
        except Exception:
            return False

    def _own_device(self, model: Model) -> str | None:
        own = self.settings.models.get(model.name.display)
        return own.device if own else None

    def offloaded_bytes(self, loaded: Loaded) -> int:
        """Weights of a loaded model that sallama keeps in RAM."""
        return self.tensors(loaded.model).offloaded(loaded.spec.cpu_moe) if loaded.spec.cpu_moe else 0

    async def _offload_ram(self, exclude: str) -> int | None:
        """Bytes of experts that may still go to RAM; None: unknown."""
        sch = self.settings.scheduler
        budget = sch.offload_max_ram_bytes - sum(
            self.offloaded_bytes(l) for k, l in self._loaded.items() if k != exclude)
        ram = await asyncio.to_thread(self._ram_reader)
        if ram and "available" in ram:
            budget = min(budget, ram["available"] - sch.ram_reserve_bytes)
        return budget

    async def _least_offload(self, model: Model, spec: ModelSpec, gpus: list[dict],
                             free: dict[int, int], at_least: int = 0
                             ) -> tuple[ModelSpec, dict[int, int]] | None:
        """``spec`` in the layout that fits in ``free`` and slows requests
        least: over both GPUs with another split, on one GPU, or with some of
        its experts in RAM."""
        if not self.may_offload(model):
            return None
        best = cheapest(
            self._layouts(model, spec, gpus, free), free,
            lambda layout: self.estimate(model, self._laid_out(spec, layout), gpus),
            ram_of=self.tensors(model).offloaded, ram_budget=await self._offload_ram(spec.name), at_least=at_least)
        return (self._laid_out(spec, best[0]), best[1]) if best else None

    def _layouts(self, model: Model, spec: ModelSpec, gpus: list[dict], free: dict[int, int]) -> list[Layout]:
        """The layouts this model may have here, the best first."""
        own = self._own_device(model)
        devices = devices_of(own, len(gpus)) if own else [g["index"] for g in gpus]
        prefer = None
        if len(devices) == 2:  # near the split of the settings, else in proportion to the cards
            prefer = split_ratio(spec.extra_args, devices, {g["index"]: g["total"] for g in gpus})[devices[0]]
        return layouts(self.tensors(model).experts, devices, {g["index"]: g.get("link") for g in gpus},
                       free=free, prefer=prefer)

    @staticmethod
    def _laid_out(spec: ModelSpec, layout: Layout) -> ModelSpec:
        return replace(spec, device=",".join(f"CUDA{d}" for d in layout.devices), cpu_moe=layout.layers,
                       split=layout.split)

    @staticmethod
    def _layout_text(spec: ModelSpec) -> str:
        text = spec.device or "the GPUs"
        if spec.split:
            text += " split " + "/".join(map(str, spec.split))
        return text + (f" with the experts of {spec.cpu_moe} layers in RAM" if spec.cpu_moe else "")

    async def _plan_offload(self, model: Model, spec: ModelSpec, gpus: list[dict], free: dict[int, int],
                            residents: list[Resident], now: float, priority: str
                            ) -> tuple[ModelSpec, list[str], dict[int, int]] | None:
        """A layout that unloads no model in use: (spec, models to unload
        that nobody used lately, need)."""
        if not self.may_offload(model):
            return None
        sch = self.settings.scheduler
        idle = [r for r in residents if not (r.pinned or r.busy) and now - r.last_used >= sch.offload_protect
                and now - r.loaded_at >= sch.min_residency]
        room = dict(free)
        for r in idle:
            for d, b in r.vram.items():
                room[d] = room.get(d, 0) + b
        found = await self._least_offload(model, spec, gpus, room)
        if found is None:
            return None
        option, need = found
        choice = choose_victims(need, free, idle, now, priority=priority, min_residency=sch.min_residency)
        return (option, choice.victims, need) if choice.enough else None

    async def _shrinkable(self, model: Model, spec: ModelSpec, gpus: list[dict], free: dict[int, int],
                          residents: list[Resident]) -> tuple[ModelSpec, bool, str] | None:
        """A loaded model that could have more experts in RAM and still run
        next to this one: (placement of this one, moved, that model). Even
        one just loaded: both stay from then on, so it is no thrashing."""
        for r in residents:
            item = self._loaded.get(r.name)
            if r.pinned or r.busy or item is None or not self.may_offload(item.model):
                continue
            if item.spec.cpu_moe >= len(self.tensors(item.model).experts):
                continue
            room = {d: b + r.vram.get(d, 0) for d, b in free.items()}
            for option, auto in self._placements(model, spec, gpus):
                need = self.estimate(model, option, gpus)
                if any(b > room.get(d, 0) for d, b in need.items()):
                    continue
                left = {d: b - need.get(d, 0) for d, b in room.items()}
                if await self._least_offload(item.model, self.spec(item.model), gpus, left) is not None:
                    return option, auto, r.name
        return None

    async def _more_offload(self, model: Model, spec: ModelSpec) -> ModelSpec | None:
        """After an out-of-memory start: a layout for the memory free now."""
        gpus = await asyncio.to_thread(self._gpu_reader)
        free, _ = self.free_for_decision(gpus, exclude=spec.name)
        # The estimate that said it would fit was wrong: go two steps further.
        chosen = spec.cpu_moe or spec.split
        least = min(spec.cpu_moe + 2 * OFFLOAD_STEP, len(self.tensors(model).experts)) if chosen else 0
        if chosen and least <= spec.cpu_moe:
            return None  # all of them are in RAM already
        found = await self._least_offload(model, spec, gpus, free, at_least=least)
        return found[0] if found else None

    async def _restore_full(self) -> None:
        """Move a model partly in RAM back to the GPU once there is room, one
        per call: while nobody uses it, or between two requests when it is in
        steady use and gains much (2026-12-25: gemma4:26b ran slowly for 40
        minutes because its requests were never a minute apart)."""
        sch, now = self.settings.scheduler, time.time()
        protect = sch.offload_protect
        for key, loaded in list(self._loaded.items()):
            running = bool(loaded.inflight or loaded.waiting)
            idle = 0.0 if running else now - loaded.last_used
            if (loaded.extra_instance or loaded.spec.kind in speech.FAMILIES or key in self._growing
                    or now - loaded.engine.loaded_at < protect or idle >= protect
                    or now - self._drain_failed.get(key, 0.0) < protect):
                continue
            gpus = await asyncio.to_thread(self._gpu_reader)
            squeezed = None if loaded.spec.cpu_moe else self._squeezed(
                loaded.engine, loaded.spec, loaded.model, {g["index"]: g["total"] for g in gpus})
            if not squeezed and not (loaded.spec.cpu_moe and loaded.auto_placed):
                continue
            free, _ = self.free_for_decision(gpus, exclude=key)
            for d, b in self.vram_of(loaded, gpus).items():
                free[d] = free.get(d, 0) + b
            for r in self.residents(gpus, exclude=key):  # nobody uses these: loading it again unloads them
                if not (r.pinned or r.busy) and now - r.last_used >= protect and now - r.loaded_at >= sch.min_residency:
                    for d, b in r.vram.items():
                        free[d] = free.get(d, 0) + b
            base = replace(self.spec(loaded.model), ctx_size=loaded.spec.ctx_size)
            full = any(all(b <= free.get(d, 0) for d, b in self.estimate(loaded.model, o, gpus).items())
                       for o, _ in self._placements(loaded.model, base, gpus))
            if squeezed:
                gain = (squeezed[1] - squeezed[0]) / squeezed[1] if full else 0.0
            else:
                found = None if full else await self._least_offload(loaded.model, base, gpus, free)
                left = 0 if full else found[0].cpu_moe if found else loaded.spec.cpu_moe
                full = left == 0
                gain = (loaded.spec.cpu_moe - left) / max(1, len(self.tensors(loaded.model).experts))
            busy = running or idle < UPGRADE_IDLE
            if gain <= 0 or (gain < UPGRADE_SHARE and (busy or not full)):
                continue
            log.info("%s: room on the GPU again; reloading it with less in RAM%s", key,
                     " between two requests" if busy else "")
            try:
                if await (self._reload_between(key) if busy else self.reload(key, timeout=0)):
                    after = self._loaded.get(key)
                    if after is not None and not busy:
                        after.last_used = loaded.last_used  # upkeep, not use
                    self.congestion_event(key, "restored_full", device=after.spec.device or "" if after else "",
                                          detail=f"{squeezed[0]}/{squeezed[1]} layers were on the GPU" if squeezed
                                          else f"experts in RAM: {loaded.spec.cpu_moe} -> "
                                                 f"{after.spec.cpu_moe if after else '?'} layers")
            except TimeoutError:
                pass  # busy again: next time
            return

    async def _reload_between(self, key: str) -> bool:
        """Reload a model in steady use: running requests finish, new ones
        wait. If they take longer than ``DRAIN_WAIT`` the new ones go ahead,
        and it is tried again after ``offload_protect``."""
        if key in self._growing:
            return False  # its context is growing: that reload finds the room too
        event = self._growing[key] = asyncio.Event()
        try:
            deadline = time.monotonic() + DRAIN_WAIT
            while not await self.unload(key, "reload"):
                if key not in self._loaded:
                    return False
                if time.monotonic() > deadline:
                    self._drain_failed[key] = time.time()
                    log.info("%s: its requests take long; it stays as it is for now", key)
                    return False
                await asyncio.sleep(0.05)
            await self.load(key)
            return True
        finally:
            del self._growing[key]
            event.set()

    # ── number of slots (M8) ─────────────────────────────────────────────
    def _tunable(self, model: Model) -> bool:
        """sallama may choose its number of slots: ``self_tune: apply`` and
        no ``parallel`` set by hand."""
        own = self.settings.models.get(model.name.display)
        sch = self.settings.scheduler
        return sch.self_tune == "apply" and sch.affinity and not (own and own.parallel)

    def _slot_advice(self, key: str, loaded: Loaded) -> Advice | None:
        own = self.settings.models.get(loaded.model.name.display)
        if loaded.extra_instance or not loaded.slots or (own and own.parallel):
            return None
        sch = self.settings.scheduler
        return self.learned.slots.advise(
            self._layout(key, loaded), loaded.spec.parallel, most=sch.slots_max,
            base=self.model_settings(loaded.model).parallel or 1, now=time.time())

    def slot_advice(self) -> list[dict]:
        """What the rule would change now, for ``self_tune: suggest``."""
        if self.settings.scheduler.self_tune == "off":
            return []
        out = []
        for key, loaded in self._loaded.items():
            advice = self._slot_advice(key, loaded)
            if advice is not None:
                out.append({"model": key, "slots": loaded.spec.parallel, "advised": advice.slots,
                            "reason": advice.reason, "expected_tok_s": round(advice.expected, 1)})
        return out

    async def _tune_slots(self) -> None:
        """Follow ``learn.SlotRule``: change the slots of one idle model, or
        say what would change. Judge the last change once it can be."""
        sch, rule, now = self.settings.scheduler, self.learned.slots, time.time()
        if sch.self_tune == "off":
            return
        for key, loaded in list(self._loaded.items()):
            slots, layout = loaded.spec.parallel, self._layout(key, loaded)
            if key in self._on_trial and slots == self.tuned.get(key, (0, 0))[0] and rule.helps(layout, slots):
                self._on_trial.discard(key)
                log.info("%s: %d slots kept: %.0f tok/s in all", key, slots, rule.total(layout, slots))
                self.reqlog.change_judged(key, slots, "kept", rule.total(layout, slots))
            advice = self._slot_advice(key, loaded)
            if advice is None:
                continue
            if sch.self_tune != "apply":
                if (key, advice.slots) not in self._advised:
                    self._advised.add((key, advice.slots))
                    log.info("suggestion: %d slots for %s, not %d: %s (sallama set %s parallel %d)", advice.slots,
                             key, slots, advice.reason, key, advice.slots)
                continue
            if loaded.inflight or loaded.waiting or now - loaded.last_used < UPGRADE_IDLE:
                continue
            if await self._change_slots(key, loaded, advice):
                return  # one at a time

    async def _change_slots(self, key: str, loaded: Loaded, advice: Advice) -> bool:
        rule, before = self.learned.slots, loaded.spec.parallel
        fewer = advice.slots < before
        old = self.tuned.get(key)
        ctx = loaded.spec.ctx_size
        if fewer:
            rule.refused[(key, before)] = time.time()
        else:
            limit = self.context_limit(loaded.model)
            own = self.settings.models.get(loaded.model.name.display)
            if advice.ctx > ctx:  # they share one context: long requests must fit beside each other
                ctx = ctx if own and own.ctx_size else context_step(advice.ctx, ctx, limit)
            if advice.ctx > ctx or not await self._fits_beside(
                    loaded, replace(loaded.spec, parallel=advice.slots, ctx_size=ctx)):
                rule.refused[(key, advice.slots)] = time.time() - REFUSED + NO_ROOM_RETRY
                log.info("%s: no room for %d slots (%d tokens of context)", key, advice.slots, max(ctx, advice.ctx))
                return False
        advice.ctx = ctx
        self.tuned[key] = (advice.slots, ctx)
        log.info("%s: from %d to %d slots, context %d: %s", key, before, advice.slots, ctx, advice.reason)
        try:
            if not await self.reload(key, timeout=0):
                raise TimeoutError
        except TimeoutError:  # busy again, or gone: next time
            self._untune(key, old)
            if fewer:
                rule.refused.pop((key, before), None)
            return False
        except Exception as exc:
            log.warning("%s did not load with %d slots: %s", key, advice.slots, exc)
            self._untune(key, old)
            rule.refused[(key, advice.slots)] = time.time()
            return True
        if (after := self._loaded.get(key)) is not None:
            after.last_used = loaded.last_used  # upkeep, not use
        if fewer:
            self._on_trial.discard(key)
            self.reqlog.change_judged(key, before, "undone", advice.speed)
        else:
            self._on_trial.add(key)
            self.reqlog.changed(key, before, advice)
        rule.answered(key)
        return True

    # ── scheduler settings (M8 phase 4) ──────────────────────────────────
    def _recall_knobs(self) -> None:
        """The tuner's report and changes from before a restart."""
        with contextlib.suppress(OSError, ValueError):
            self.tuner_report = dict(json.loads(self._tuner_path.read_text()))
        for c in self.reqlog.knob_changes():
            if c["outcome"] in ("undone", "by hand"):
                self._keep_knob(c["knob"], c["before"])
            else:
                self.settings.tuned[c["knob"]] = c["after"]
        self.settings.use_tuned()

    def _keep_knob(self, knob: str, before: float) -> None:
        """Back to ``before``: an earlier change of the tuner, or the file's value."""
        earlier = [c for c in self.reqlog.knob_changes() if c["knob"] == knob and c["outcome"] == "kept"
                   and c["after"] == before]
        if earlier:
            self.settings.tuned[knob] = before
        else:
            self.settings.tuned.pop(knob, None)

    def _tuner_due(self, now: float) -> bool:
        if self.settings.scheduler.self_tune == "off" or not self.reqlog.on or self._tuning:
            return False
        here, last = time.localtime(now), time.localtime(self.tuner_report.get("at") or 0)
        if here.tm_hour < TUNE_HOUR or here[:3] == last[:3]:
            return False
        return all(not l.inflight and not l.waiting and now - l.last_used >= TUNE_IDLE
                   for l in self._loaded.values())

    def _tuner_facts(self, trace: dict, gpus: list[dict]) -> dict:
        """Per instance in the log: where it can go and what it takes there."""
        out = {}
        for key in dict.fromkeys(r["model"] for r in trace["requests"]):
            name, placement = split_key(key)
            try:
                model = self.store.get(name)
                spec = self.instance_spec(model, placement)
                options = [spec] if placement else [o for o, _ in self._placements(model, spec, gpus)]
                facts = {"options": [self.estimate(model, o, gpus) for o in options], "ctx": spec.ctx_size,
                         "size": sum(self._file_size(p) for p in self.weight_files(model)),
                         "pinned": not placement and self.pinned(model)}
                # Its own or its kind's (speech: 10 minutes); else the setting being tuned.
                facts["keep_alive"] = replace(self.settings, keep_alive=None).model_settings(name, spec.kind).keep_alive
                need = facts["options"][0]
                if spec.kind == "completion" and need:
                    size, contexts = spec.ctx_size, [(spec.ctx_size, 0)]
                    base = sum(self.estimate(model, spec, gpus, cap=False).values())
                    while (size := size * 2) <= self.context_limit(model):
                        larger = self.estimate(model, replace(spec, ctx_size=size), gpus, cap=False)
                        contexts.append((size, max(0, sum(larger.values()) - base)))
                    facts["contexts"] = contexts
                if not placement and self.may_offload(model):
                    layers = len(self.tensors(model).experts)
                    facts["layers"] = layers
                    facts["layouts"] = [(o.layers, self.estimate(model, self._laid_out(spec, o), gpus))
                                        for o in self._layouts(model, spec, gpus, {})
                                        if not o.split or o.split[0] % 10 == 0]
                out[key] = facts
            except Exception as exc:  # no longer installed: its requests are left out
                log.debug("tuner: %s left out: %s", key, exc)
        return out

    async def tune(self) -> dict:
        """Run the tuner on the request log now, and act on what it says
        (``self_tune: apply``) or report it."""
        if not self.reqlog.on:
            raise ValueError("the request log is off (request_log_days)")
        if self._tuning:
            raise ValueError("the tuner is running already")
        self._tuning = True
        try:
            now, settings = time.time(), self.settings
            gpus = await asyncio.to_thread(self._gpu_reader)
            other = self._other_vram(gpus)
            trace = await asyncio.to_thread(self.reqlog.trace, now - TUNE_DAYS * 86400)
            changes = await asyncio.to_thread(self.reqlog.knob_changes)
            apply = settings.scheduler.self_tune == "apply"
            for c in changes:
                if not c["outcome"] and c["knob"] in settings.by_hand:  # set by hand since: not ours to judge
                    self.reqlog.knobs_judged(c["at"], c["outcome"] or "by hand", None)
                    settings.tuned.pop(c["knob"], None)
                    c["outcome"] = "by hand"
            trial = [c for c in changes if not c["outcome"]] if apply else []
            undone = {c["knob"] for c in changes
                      if c["outcome"] == "undone" and now - (c["outcome_at"] or 0) < TUNE_REST * 86400}
            knobs = {k: settings.knob(k) for k in (*tuner.KNOBS, "cooldown", "park_min_tokens")}
            job = {**trace, "now": now, "models": await asyncio.to_thread(self._tuner_facts, trace, gpus),
                   "totals": {g["index"]: g["total"] - other.get(g["index"], 0) for g in gpus}, "knobs": knobs,
                   "fixed": sorted(undone | (settings.by_hand & set(tuner.KNOBS)))}
            if trial:
                job["trial"] = {"at": trial[-1]["at"],
                                "before": {c["knob"]: c["before"] for c in trial if c["at"] == trial[-1]["at"]}}
            report = {"at": now, **await self._run_tuner(job)}
            report["before"] = {k: knobs[k] for k in report.get("change") or {}}
            if trial and report.get("verdict"):
                self._judge_knobs(trial[-1]["at"], job["trial"]["before"], report["verdict"])
            elif apply and report.get("change"):
                for knob, value in report["change"].items():
                    self.reqlog.knob_changed(now, knob, knobs[knob], value, report["gain_s"])
                    settings.tuned[knob] = value
                    log.info("tuner: %s from %g to %g: saves about %.0f s a day", knob, knobs[knob], value,
                             report["gain_s"])
                settings.use_tuned()
                self._refresh_keep_alive()
                report["applied"] = True
            elif report.get("change"):
                log.info("tuner suggests %s: saves about %.0f s a day (sallama history)",
                         ", ".join(f"{k} {v:g}" for k, v in report["change"].items()), report["gain_s"])
            self.tuner_report = report
            with contextlib.suppress(OSError):
                self._tuner_path.write_text(json.dumps(report))
            return report
        finally:
            self._tuning = False

    def _judge_knobs(self, at: float, before: dict, verdict: dict) -> None:
        self.reqlog.knobs_judged(at, verdict["outcome"], verdict["measured"])
        log.info("tuner: the change of %s is %s (%s s a day)", ", ".join(before), verdict["outcome"],
                 verdict["measured"])
        if verdict["outcome"] == "undone":
            for knob, value in before.items():
                self._keep_knob(knob, value)
            self.settings.use_tuned()
            self._refresh_keep_alive()

    def _refresh_keep_alive(self) -> None:
        for item in self.running():
            item.keep_alive = self.default_keep_alive(item.model, item.extra_instance)

    async def _run_tuner(self, job: dict) -> dict:
        """In a process of its own: minutes of arithmetic must not hold up a request."""
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "sallama.tuner", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(json.dumps(job).encode()), TUNE_TIMEOUT)
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"tuner failed: {err.decode(errors='replace').strip()[-400:]}")
        return json.loads(out)

    async def _watch_today(self) -> None:
        try:
            await self.watch.run(everything=time.time() - (self.watch.state["at"] or 0) > 20 * 3600)
        except Exception:
            self.watch.next_at = time.time() + 3600
            log.exception("model watch failed")

    def gpu_bytes(self, name: str) -> dict[int, int]:
        """GPU memory a loaded model's engines use now, per GPU."""
        pids = {i.engine.pid for i in self.running() if i.model.name.display == name and i.engine.pid}
        return {g["index"]: sum(b for p, b in g.get("pids", {}).items() if p in pids) for g in self._gpu_reader()}

    async def _tune_tonight(self) -> None:
        try:
            await self.tune()
        except Exception as exc:
            log.warning("tuner: %s", exc or type(exc).__name__)
            self.tuner_report = {**self.tuner_report, "at": time.time(), "error": str(exc) or type(exc).__name__}

    def _untune(self, key: str, old: tuple[int, int] | None) -> None:
        if old is None:
            self.tuned.pop(key, None)
        else:
            self.tuned[key] = old

    async def _fits_beside(self, loaded: Loaded, spec: ModelSpec) -> bool:
        """``spec`` would fit in place of ``loaded``, unloading nothing else."""
        gpus = await asyncio.to_thread(self._gpu_reader)
        if not gpus:
            return True
        free, _ = self.free_for_decision(gpus, exclude=loaded.key)
        for d, b in self.vram_of(loaded, gpus).items():
            free[d] = free.get(d, 0) + b
        return all(b <= free.get(d, 0) for d, b in self.estimate(loaded.model, spec, gpus, cap=False).items())

    def _freeing_soon(self, names: list[str]) -> bool:
        """Some of these loaded models will become evictable (busy or too new, not pinned)."""
        for name in names:
            item = self._loaded.get(name)
            if item is not None and not self.is_pinned(item):
                return True
        return False

    # ── circuit breaker and ladder (M6 phase 3) ──────────────────────────
    def ladder(self, model: Model) -> list[str]:
        try:
            steps = self.model_settings(model).on_congestion
        except Exception:
            steps = None
        return parse_ladder(steps or self.settings.scheduler.on_congestion)  # "refuse" last, whatever was set

    def steps_before_refuse(self, model: Model) -> list[str]:
        """The model's ladder steps this server can take, before refusing."""
        steps = self.ladder(model)
        return [s for s in steps[:steps.index("refuse")]
                if s in self.fallbacks and self.step_applies.get(s, lambda m: True)(model)]

    def breaker(self, key: str) -> Breaker:
        if key not in self.breakers:
            self.breakers[key] = Breaker(key)
        return self.breakers[key]

    def _retry_after(self, key: str) -> float:
        b = self.breakers.get(key)
        now = time.time()
        if b is not None and b.state == "open":
            return max(1.0, b.until - now) if now < b.until else min(self.settings.scheduler.load_wait, PROBE_WAIT)
        return min(30.0, max(1.0, self.settings.scheduler.breaker_cooldown))

    def _unavailable(self, key: str, message: str, reason: str) -> ModelUnavailable:
        return ModelUnavailable(f"{key} cannot be loaded now: {message}", retry_after=self._retry_after(key),
                                reason=reason)

    def _breaker_gate(self, key: str, priority: str) -> bool:
        """Before loading ``key``: True if this load is a probe of an open
        breaker; raises ``ModelUnavailable`` if the breaker refuses it."""
        b = self.breakers.get(key)
        if b is None or b.state == "closed":
            return False
        now = time.time()
        if now < b.until:
            if rank(priority) < rank(b.top):  # outranks every failure that opened it
                return True
            self._refuse(key, b, priority, f"breaker open for {b.until - now:.0f} s more")
        if b.probing:
            self._refuse(key, b, priority, "a probe load is under way")
        b.probing = True
        self.congestion_event(key, "breaker", detail="half-open: probing")
        return True

    def _refuse(self, key: str, b: Breaker, priority: str, why: str):
        self.congestion_event(key, "refused", detail=f"{why} (last failure: {b.reason[:200]})")
        raise ModelUnavailable(f"{key} is unavailable: {why}. Its loads keep running out of GPU memory; "
                               f"retry later.", retry_after=self._retry_after(key), reason="breaker_open")

    def _breaker_probe_done(self, key: str) -> None:
        b = self.breakers.get(key)
        if b is not None:
            b.probing = False

    def _breaker_success(self, key: str) -> None:
        b = self.breakers.get(key)
        if b is None:
            return
        if b.state != "closed":
            self.congestion_event(key, "breaker", detail=f"closed after {b.trips} trip(s)")
        self.breakers.pop(key, None)

    def _breaker_failure(self, key: str, priority: str, reason: str, message: str) -> None:
        sch = self.settings.scheduler
        if reason not in FAILURES or sch.breaker_threshold <= 0:
            return
        b = self.breaker(key)
        now = time.time()
        b.failures.append((now, priority))
        while b.failures and now - b.failures[0][0] > sch.breaker_window:
            b.failures.popleft()
        b.reason = f"{reason}: {message[:200]}"
        if b.state == "open" or len(b.failures) >= sch.breaker_threshold:
            b.trips = b.trips + 1 if b.state == "open" else 1
            b.state, b.opened_at = "open", now
            b.until = now + min(BREAKER_MAX_COOLDOWN, max(1.0, sch.breaker_cooldown) * 2 ** (b.trips - 1))
            b.top = min((p for _, p in b.failures), key=rank, default=priority)
            self.congestion_event(key, "breaker", detail=f"open for {b.until - now:.0f} s "
                                  f"(trip {b.trips}, {len(b.failures)} failed loads; {reason})")

    def reset_breaker(self, key: str | None = None) -> list[str]:
        """Close one breaker (by instance key or model name), or all."""
        keys = [k for k in self.breakers if key is None or k == key or split_key(k)[0] == key]
        for k in keys:
            self.breakers.pop(k, None)
            self.congestion.add(k, "breaker", detail="closed by hand")
        return keys

    # ── substitution (M6 phase 4) ────────────────────────────────────────
    def _supports_tools(self, model: Model) -> bool:
        try:
            return "tools" in str(self.metadata(model).get("tokenizer.chat_template") or "")
        except Exception:
            return False

    def _embedding_dim(self, model: Model) -> int:
        try:
            return int(gguf.arch_value(self.metadata(model), "embedding_length") or 0)
        except Exception:
            return 0

    def specialised(self, model: Model) -> bool:
        """A medical or similar model: ``substitutes: auto`` neither replaces
        it nor lets it answer for another. A list that names it does."""
        if _SPECIALISED.search(model.name.display):
            return True
        try:
            meta = self.metadata(model)
        except Exception:
            return False
        return any(_SPECIALISED.search(str(meta.get(f"general.{k}") or "")) for k in ("name", "basename", "finetune"))

    def _may_substitute(self, model: Model) -> bool:
        try:
            return bool(self.model_settings(model).substitutes) and self.kind(model) not in speech.FAMILIES
        except Exception:
            return False

    def substitute_candidates(self, model: Model, needs: dict | None = None) -> list[str]:
        """Loaded models that may serve a request for ``model``, best first:
        its ``substitutes`` list in order, or with ``auto`` the loaded models
        of the same kind and architecture no larger than it, largest first.
        Each must take the request: context window for the prompt, vision
        for images, tools for tools. Embeddings: only listed ones with the
        same output size (vectors from another model are another space)."""
        needs = needs or {}
        subs = self.model_settings(model).substitutes or []
        if not subs:
            return []
        name, kind = model.name.display, self.kind(model)
        if kind in speech.FAMILIES:
            return []
        loaded = {k: l for k, l in self._loaded.items()
                  if k != name and l.engine.alive and not l.extra_instance and l.spec.kind == kind}
        if subs == ["auto"]:
            if kind == "embedding":
                return []
            if self.specialised(model):
                return []
            arch = gguf.architecture(self.metadata(model))
            names = sorted((k for k, l in loaded.items() if not self.specialised(l.model)
                            and gguf.architecture(self.metadata(l.model)) == arch and l.model.size <= model.size),
                           key=lambda k: -loaded[k].model.size)
        else:
            names = []
            for raw in subs:
                try:
                    display = self.store.get(raw).name.display
                except Exception:
                    continue
                if display in loaded and display not in names:
                    names.append(display)
        out = []
        for k in names:
            item = loaded[k]
            if kind == "embedding":
                if self._embedding_dim(item.model) != self._embedding_dim(model) or not self._embedding_dim(model):
                    continue
            else:
                if item.spec.ctx_per_slot < int(needs.get("prompt_tokens") or 0):
                    continue
                if needs.get("vision") and item.spec.projector is None:
                    continue
                if needs.get("tools") and not self._supports_tools(item.model):
                    continue
            out.append(k)
        return out

    async def _substitute(self, model: Model, priority: str, placement: str | None,
                          reason: str) -> tuple[str, str | None] | None:
        if placement is not None:
            return None  # speech instances have their own placement ladder
        info = current_request.get()
        if info is not None and info.no_substitute:
            return None
        for candidate in self.substitute_candidates(model, info.needs if info else None):
            log.info("%s cannot be loaded now (%s); %s serves the request", model.name.display, reason, candidate)
            self.congestion_event(model.name.display, "substituted", partner=candidate, detail=reason)
            return candidate, None
        return None

    # ── CPU step and auto-demote (M6 phase 5) ────────────────────────────
    def cpu_allowed(self, model: Model) -> bool:
        """May run on the CPU: its own ``cpu_fallback``, else its kind is in
        ``cpu_kinds`` and its weights are at most ``cpu_max_gb``. Speech has
        its own CPU fallback and is not concerned."""
        try:
            kind = self.kind(model)
            if kind in speech.FAMILIES or modules.is_module(model):
                return False
            own = self.model_settings(model).cpu_fallback
        except Exception:
            return False
        if own is not None:
            return own
        sch = self.settings.scheduler
        return kind in sch.cpu_kinds and model.size <= sch.cpu_max_bytes

    def _may_run_on_cpu(self, model: Model) -> bool:
        try:
            return self.cpu_allowed(model) and (self.spec(model).device or "").lower() != "cpu"
        except Exception:
            return False

    async def _cpu_step(self, model: Model, priority: str, placement: str | None,
                        reason: str) -> tuple[str, str | None] | None:
        if placement is not None or not self._may_run_on_cpu(model):
            return None
        size = sum(self._file_size(p) for p in self.weight_files(model)) or model.size
        ram = await asyncio.to_thread(self._ram_reader)
        if ram and ram.get("available", 0) < size * CPU_RAM_FACTOR:
            log.info("%s: not enough RAM to run it on the CPU (%.1f GB free)", model.name.display,
                     ram.get("available", 0) / 1e9)
            return None
        name = model.name.display
        log.info("%s cannot be loaded on a GPU now (%s); running it on the CPU", name, reason)
        self.congestion_event(name, "cpu_fallback", device="cpu", partner=instance_key(name, "cpu"), detail=reason)
        return name, "cpu"

    def demote_count(self, name: str, now: float | None = None) -> int:
        """Congestion events of a model (any of its instances) in the last day
        that count towards moving it to the CPU."""
        since = (now or time.time()) - DEMOTE_WINDOW
        return sum(1 for e in self.congestion.recent
                   if e.at >= since and e.reason in DEMOTE_REASONS and split_key(e.model)[0] == name)

    def demote_suggestions(self) -> list[dict]:
        """Models with enough congestion to move to the CPU, as
        recommendations (unless auto_demote is off)."""
        sch = self.settings.scheduler
        if sch.auto_demote == "off":
            return []
        names = {split_key(e.model)[0] for e in self.congestion.recent if e.reason in DEMOTE_REASONS}
        out = []
        for name in sorted(names):
            try:
                model = self.store.get(name)
            except Exception:
                continue
            n = self.demote_count(name)
            if n < sch.auto_demote_threshold or not self._may_run_on_cpu(model):
                continue
            out.append({"model": name, "kind": "demote", "count": n,
                        "action": {"endpoint": "/admin/congestion/apply", "model": name},
                        "text": f"{name} met GPU memory congestion {n} times in a day. It may run on the CPU: "
                                f"set device cpu and pin it (apply), so it stops competing for GPU memory."})
        return out

    def _consider_demote(self, name: str) -> None:
        sch = self.settings.scheduler
        if sch.auto_demote == "off" or name in self._demote_noted:
            return
        if self.demote_count(name) < sch.auto_demote_threshold:
            return
        try:
            model = self.store.get(name)
        except Exception:
            return
        if not self._may_run_on_cpu(model):
            return
        self._demote_noted.add(name)
        if sch.auto_demote == "apply":
            try:
                self._spawn(self.demote(name, by="auto"))
            except RuntimeError:  # no event loop (not serving)
                self._demote_noted.discard(name)
        else:
            log.info("suggestion: %s keeps meeting GPU memory congestion; it may run on the CPU "
                     "(POST /admin/congestion/apply, or set device cpu and pin)", name)

    async def demote(self, raw_name: str, by: str = "admin") -> dict:
        """Move a model to the CPU for good: ``device: cpu`` and ``pin: true``
        written to the config, settings reloaded; its GPU instance unloaded
        once idle and the CPU one loaded (as a pin)."""
        model = self.store.get(raw_name)
        name = model.name.display
        path = self.settings.config_path
        try:
            await asyncio.to_thread(config_edit.set_model_option, path, name, "device", "cpu")
            await asyncio.to_thread(config_edit.set_model_option, path, name, "pin", True)
            self.settings.apply(await asyncio.to_thread(load_settings, path))
        except Exception:
            self._demote_noted.discard(name)
            raise
        self.congestion.add(name, "demoted_cpu", device="cpu", detail=f"by {by}: device cpu, pin on")
        log.info("%s moved to the CPU (%s)", name, by)
        unloaded = []
        for key in self.instances(name):  # GPU copies, and a CPU one from the ladder (the pin replaces it)
            item = self._loaded.get(key)
            if item is not None and (key != name or (item.spec.device or "").lower() != "cpu"):
                if await self.unload(key, "moved to cpu"):
                    unloaded.append(key)
        self.reset_breaker(name)
        self._spawn(self._load_pin(name))
        return {"model": name, "device": "cpu", "pin": True, "unloaded": unloaded}

    async def _step_down(self, model: Model, priority: str, placement: str | None,
                         exc: NoRoom) -> tuple[str, str | None] | None:
        for step in self.steps_before_refuse(model):
            try:
                alt = await self.fallbacks[step](model, priority, placement, exc.reason)
            except Exception as err:
                log.warning("congestion step %s for %s failed: %s", step, model.name.display, err)
                continue
            if alt:
                return alt
        return None

    async def _free_now(self) -> dict[int, int]:
        gpus = await asyncio.to_thread(self._gpu_reader)
        return {g["index"]: g["total"] - g["used"] for g in gpus}

    async def _start(self, spec: ModelSpec, priority: str, *, wait: float | None = None, fallbacks: bool = False,
                     model: Model | None = None):
        """Start the engine, making room when it does not fit. ``model``: it
        may start with more experts in RAM than ``spec`` says (``engine.spec``)."""
        deadline = time.monotonic() + (self.settings.scheduler.load_wait if wait is None else wait)
        if spec.slot_dir is not None:
            spec.slot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        waited = 0
        while True:
            engine = self._engine_factory(spec)
            log.info("loading %s (%s, ctx %d, device %s)", spec.name, spec.kind, spec.ctx_size, spec.device)
            started = time.monotonic()
            try:
                await engine.start()
                return engine
            except OutOfMemory as exc:
                key = spec.name
                free_now = await self._free_now()
                smaller = await self._more_offload(model, spec) if model is not None else None
                if smaller is not None:
                    log.info("%s did not fit; trying %s", key, self._layout_text(smaller))
                    self.congestion_event(key, "oom_retry", free_at_failure=free_now, **self._decided(key),
                                          detail=f"trying {self._layout_text(smaller)}")
                    spec = smaller
                    continue
                victim = await self._evict_one(spec, priority)
                if victim is not None:
                    log.info("%s did not fit; unloaded %s to make room", key, victim)
                    self.congestion_event(key, "oom_retry", victims=[victim], free_at_failure=free_now,
                                          **self._decided(key), detail=str(exc)[:300])
                    continue
                if isinstance(exc, ImageOutOfMemory) and not spec.image_cpu:
                    log.info("%s: no GPU memory for its image part; running that on the CPU", key)
                    self.congestion_event(key, "oom_retry", free_at_failure=free_now, **self._decided(key),
                                          detail="image part on the CPU")
                    spec = replace(spec, image_cpu=True)
                    continue
                waitable = self._waitable(spec)
                if waitable and fallbacks and time.monotonic() >= deadline:
                    log.info("%s did not fit within %.0f s; stepping down", key, wait or 0)
                    raise NoRoom(str(exc), reason="load_wait") from exc
                if time.monotonic() < deadline and waitable:
                    if not waited:
                        log.info("%s did not fit; waiting for busy models to finish", key)
                        self.congestion_event(key, "oom_retry", free_at_failure=free_now, **self._decided(key),
                                              detail="waiting for busy models: " + str(exc)[:250])
                    waited += 1
                    await self._until_room(spec, priority, free_now, deadline)
                    continue
                self.stats.load(key, time.monotonic() - started, ok=False, error=str(exc)[:300])
                reason = "load_wait_timeout" if waitable else "oom_failed"
                self.congestion_event(key, reason, free_at_failure=free_now, **self._decided(key),
                                      detail=str(exc)[:300])
                exc.congestion_recorded = True
                exc.congestion_reason = reason
                raise
            except Exception as exc:
                self.stats.load(spec.name, time.monotonic() - started, ok=False, error=str(exc)[:300])
                raise

    async def _until_room(self, spec: ModelSpec, priority: str, free: dict[int, int], deadline: float) -> None:
        """Before starting an engine that did not fit again: until a model in
        its way can go (it is unloaded), or memory was freed."""
        while True:
            await asyncio.sleep(0.5)
            victim = await self._evict_one(spec, priority)
            if victim is not None:
                log.info("%s: unloaded %s to make room", spec.name, victim)
                return
            now = await self._free_now()
            if not now or time.monotonic() >= deadline or any(
                    now.get(d, 0) > free.get(d, 0) + SAFETY for d in devices_of(spec.device)):
                return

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
            if await self._evict_for(victim, spec.name):
                return victim
        return None

    @contextlib.asynccontextmanager
    async def use(self, raw_name: str, keep_alive=None, priority: str | None = None,
                  session: Session | None = None, placement: str | None = None,
                  _fallback: bool = False) -> AsyncIterator[Lease]:
        """Yield a loaded model once a slot is free; load it first if needed.

        ``keep_alive`` from the request wins; otherwise the model's setting.
        ``priority`` orders the wait for a load and for a slot. With a
        ``session`` (chat models), the lease names the slot to send it to.
        ``placement`` (speech): an instance on that device ("cpu", "CUDA1")
        instead of the default one.
        """
        model = self.store.get(raw_name)
        name = model.name.display
        placement = self._instance_placement(model, placement)
        key = instance_key(name, placement)
        ms = self.model_settings(model)
        info = current_request.get()
        if priority is None:
            priority = classify(
                self.settings.priority_rules, header=info.header if info else None,
                client=info.client if info else "", addr=info.addr if info else "",
                user_agent=info.user_agent if info else "", model=name, model_priority=ms.priority,
                default=self.settings.default_priority,
            )
        if info is not None:
            info.priority = priority
        extra = placement is not None
        ka = -1.0 if ms.pin and not extra else parse_keep_alive(keep_alive, self.default_keep_alive(model, extra))
        since = time.time()
        self.activity[key].hit(since, priority)
        ticket = (since, priority)
        self._pending[key].append(ticket)
        gate = self.gate(key)
        alt = None
        try:
            if placement is None and not _fallback:
                alt = await self._fit_context(model, key)
                while key in self._growing:  # being reloaded: larger, or back on the GPU
                    await self._growing[key].wait()
            try:
                if alt is None:
                    async with self._locks[key]:
                        loaded = await self._ensure_loaded(model, priority, placement, fallbacks=not _fallback)
                        loaded.waiting += 1
                        loaded.keep_alive = ka
            except NoRoom as exc:
                alt = await self._step_down(model, priority, placement, exc)
                if alt is None and exc.failed:
                    raise self._unavailable(key, str(exc), exc.reason) from exc
                if alt is None:  # no step applied: try the load in full, then refuse
                    async with self._locks[key]:
                        loaded = await self._ensure_loaded(model, priority, placement)
                        loaded.waiting += 1
                        loaded.keep_alive = ka
            if alt is None:
                try:
                    slot_wait = await gate.acquire(priority)
                finally:
                    loaded.waiting -= 1
        finally:
            self._pending[key].remove(ticket)
        if alt is not None:
            # Served by another model or placement (a ladder step): no slot of
            # this conversation is claimed there, its cache stays with its model.
            async with self.use(alt[0], keep_alive, priority, placement=alt[1], _fallback=True) as lease:
                lease.routed_from = key
                yield lease
            return
        loaded.inflight += 1
        loaded.clock.change(+1)
        wait_s = time.time() - since
        if info is not None:
            info.wait_s = wait_s
            info.served = Served(
                key, getattr(loaded.engine, "loaded_at", 0.0) or 0.0, loaded.inflight, loaded.spec.parallel,
                len(self._pending[key]), loaded.spec.ctx_size, loaded.spec.cpu_moe, loaded.spec.device or "",
                slot_wait, loaded.clock)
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
            loaded.clock.change(-1)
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
        rule = self.learned.parks
        if sch.self_tune != "off" and state.tokens > 0:
            now = time.time()
            case = rule.leaving(key, state.owner, state.client, state.tokens,
                                self.learned.speeds.read_seconds(self._layout(key, loaded), state.tokens), now)
            if sch.self_tune == "apply" and not rule.obey(case):
                self.reqlog.park_skipped(key, file_name(state.owner), tokens=state.tokens, client=state.client)
                log.info("%s: slot %d (%d tokens) not parked: unlikely to be worth it", key, i, state.tokens)
                return
        started = time.monotonic()
        ps = await self.parking.park_slot(key, loaded.spec.fingerprint(self._engine_id()), loaded.engine, i,
                                          state.owner, client=state.client)
        if ps is not None:
            rule.save[key].add(ps.tokens, time.monotonic() - started)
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
            if switching and self.learned.parks.returned(key, session.key, time.time()):
                self.reqlog.park_missed(key, file_name(session.key), self.settings.scheduler.cooldown)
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
                started = time.monotonic()
                restored = await self.parking.restore_session(key, fp, loaded.engine, session.key, i)
                if restored:
                    self.learned.parks.restore[key].add(restored, time.monotonic() - started)
                    loaded.restores += 1
                    state.tokens = restored
                    log.info("%s: restored %d tokens of a parked conversation into slot %d", key, restored, i)
            state.owner, state.prefix = session.key, session.prefix
            info = current_request.get()
            state.client = info.label if info is not None else ""
            return i, restored
        except BaseException:
            state.busy = False
            raise

    def slot_info(self, loaded: Loaded) -> list[dict]:
        return [{"id": i, "session": s.owner, "busy": s.busy, "tokens": s.tokens, "used_at": s.used_at}
                for i, s in enumerate(loaded.slots)]

    def _instance_placement(self, model: Model, placement: str | None) -> str | None:
        """None when ``placement`` is where the default instance runs (or would)."""
        if not placement:
            return None
        default = self._loaded.get(model.name.display)
        device = default.spec.device if default is not None else self.spec(model).device
        return None if (device or "").lower() == placement.lower() else placement

    async def load(self, raw_name: str, priority: str = "interactive", force: bool = False) -> Loaded:
        """Load without a request (admin, pins): stays for the model's keep_alive.
        ``raw_name`` may be an instance key (``stt/x@cpu``). ``force`` (an
        operator's load) closes the instance's circuit breaker first."""
        name, placement = split_key(raw_name)
        model = self.store.get(name)
        placement = self._instance_placement(model, placement)
        if force:
            self.reset_breaker(instance_key(model.name.display, placement))
        async with self._locks[instance_key(model.name.display, placement)]:
            loaded = await self._ensure_loaded(model, priority, placement)
            loaded.keep_alive = self.default_keep_alive(model, placement is not None)
            loaded.last_used = time.time()
            return loaded

    def pending_restart(self, loaded: Loaded) -> bool:
        """Settings changed since it loaded: the new ones apply on reload."""
        try:
            spec = self.spec(loaded.model)
            if loaded.auto_placed or loaded.extra_instance:
                spec = replace(spec, name=loaded.spec.name, device=loaded.spec.device)
            if loaded.auto_placed and loaded.spec.cpu_moe and self.may_offload(loaded.model):
                spec = replace(spec, cpu_moe=loaded.spec.cpu_moe)
            if loaded.auto_placed and self.may_offload(loaded.model):
                spec = replace(spec, split=loaded.spec.split)
            if loaded.spec.image_cpu:  # for lack of room, not a setting
                spec = replace(spec, image_cpu=True)
            if self.ctx_want.get(loaded.key, 0) > spec.ctx_size:
                spec = replace(spec, ctx_size=loaded.spec.ctx_size)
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

    def instances(self, name: str) -> list[str]:
        """Loaded keys of a model: its default instance and any ``name@…``."""
        return [k for k in self._loaded if k == name or (k.startswith(name + "@") and split_key(k)[0] == name)]

    async def unload_all(self, name: str, reason: str = "admin") -> bool:
        """Unload every instance of a model (an instance key unloads just that one)."""
        keys = [name] if split_key(name)[1] else self.instances(name)
        results = [await self.unload(k, reason) for k in keys]
        return bool(results) and all(results)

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
        if reason not in (GROW, "reload"):
            self.ctx_want.pop(key, None)  # the next load starts small again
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
            if not size:
                continue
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
                pinned = self.is_pinned(loaded)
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
            if tick % 6 == 3:
                try:
                    await self._restore_full()
                except Exception:
                    log.exception("moving a model back to the GPU failed")
            if tick % 6 == 2 and self._tuner_due(now):
                self._spawn(self._tune_tonight())
            if tick % 6 == 4 and self.watch.due(now):
                self._spawn(self._watch_today())
            if tick % 6 == 5:
                try:
                    await self._tune_slots()
                except Exception:
                    log.exception("changing the number of slots failed")
            if tick % 6 == 1:
                self.congestion.keep_days = self.settings.scheduler.congestion_log_days
                self.reqlog.keep_days = self.settings.scheduler.request_log_days
                self.reqlog.open()  # if it was turned on since
                self.reqlog.prune()
                self.learned.parks.keep_s = self.settings.scheduler.cooldown
                self.learned.parks.expire(now)
                try:
                    await self._cooldown_tick()
                except Exception:
                    log.exception("cool-down upkeep failed")
