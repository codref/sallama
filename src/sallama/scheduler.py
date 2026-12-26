"""Scheduling decisions, kept free of I/O so they can be tested on their own.

- Priority classes, and which class a request belongs to (``classify``).
- ``PriorityGate``: a semaphore that lets waiters in by class, then by arrival.
  One gate per model admits requests to its slots; one global gate orders
  model loads, so two loads never count the same free memory.
- ``estimate_vram``: memory a model needs per GPU, from its GGUF metadata.
  A measurement from an earlier load of the same settings replaces it.
- ``choose_victims``: which loaded models to unload so another one fits,
  by eviction score (§4 rule 4 of PLAN.md).
"""

from __future__ import annotations

import asyncio
import contextvars
import fnmatch
import heapq
import itertools
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from .layout import layer_devices

# Highest first. Speech is above everything (live audio cannot wait).
PRIORITIES = ("speech", "interactive", "helper", "batch")
# How much a recent request of each class counts when deciding what to keep.
WEIGHT = {"speech": 8.0, "interactive": 4.0, "helper": 2.0, "batch": 1.0}


def rank(priority: str) -> int:
    """0 for the highest class. Unknown classes rank as interactive."""
    try:
        return PRIORITIES.index(priority)
    except ValueError:
        return PRIORITIES.index("interactive")


def check_priority(value: str) -> str:
    text = str(value).strip().lower()
    if text not in PRIORITIES:
        raise ValueError(f"priority must be one of: {', '.join(PRIORITIES)}")
    return text


# ── who is asking ────────────────────────────────────────────────────────────

MATCH_KEYS = ("client", "addr", "user_agent", "model")


@dataclass
class Rule:
    """Requests matching every given field get ``priority``. Fields are globs."""

    priority: str
    client: str | None = None  # X-Sallama-Client header
    addr: str | None = None  # source address
    user_agent: str | None = None
    model: str | None = None

    @property
    def on_client(self) -> bool:
        return bool(self.client or self.addr or self.user_agent)

    def matches(self, *, client: str, addr: str, user_agent: str, model: str) -> bool:
        pairs = ((self.client, client), (self.addr, addr), (self.user_agent, user_agent), (self.model, model))
        if not any(pattern for pattern, _ in pairs):
            return False
        return all(pattern is None or fnmatch.fnmatchcase(value.lower(), pattern.lower()) for pattern, value in pairs)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (*MATCH_KEYS, "priority") if getattr(self, k) is not None}

    @classmethod
    def parse(cls, raw: dict) -> "Rule":
        if not isinstance(raw, dict):
            raise ValueError(f"a priority rule must be a mapping, not {raw!r}")
        unknown = set(raw) - {*MATCH_KEYS, "priority", "class"}
        if unknown:
            raise ValueError(f"unknown rule field(s): {', '.join(sorted(unknown))}")
        prio = raw.get("priority", raw.get("class"))
        if prio is None:
            raise ValueError("a priority rule needs a priority")
        rule = cls(check_priority(prio), **{k: str(raw[k]) for k in MATCH_KEYS if raw.get(k) not in (None, "")})
        if not any(getattr(rule, k) for k in MATCH_KEYS):
            raise ValueError(f"a priority rule must match on one of: {', '.join(MATCH_KEYS)}")
        return rule


@dataclass
class RequestInfo:
    """Who sent the request being served (set per HTTP request by the API),
    and what the scheduler made of it."""

    client: str = ""  # X-Sallama-Client
    addr: str = ""
    user_agent: str = ""
    header: str | None = None  # X-Sallama-Priority
    session_header: str | None = None  # X-Session-Id
    priority: str = ""  # decided by the scheduler
    wait_s: float = 0.0  # queued before running
    session: str = ""  # conversation key (sessions.py), chat requests only
    slot: int | None = None  # engine slot it ran in
    restored: int = 0  # tokens of its parked cache restored before it ran
    # What the request needs of a model serving it in place of the one named
    # (M6 substitution): prompt_tokens (estimate), vision, tools.
    needs: dict = field(default_factory=dict)
    no_substitute: bool = False  # X-Sallama-No-Substitute
    num_ctx: int = 0  # Ollama's option: the context the client would like
    served: object = None  # reqlog.Served: where it ran, for the request log

    @property
    def label(self) -> str:
        """Short name for the Requests screen."""
        if self.client:
            return self.client
        if self.user_agent:
            return self.user_agent.split()[0].split("/")[0][:24]
        return self.addr


current_request: contextvars.ContextVar[RequestInfo | None] = contextvars.ContextVar("sallama_request", default=None)


def classify(
    rules: Iterable[Rule], *, header: str | None, client: str = "", addr: str = "", user_agent: str = "",
    model: str = "", model_priority: str | None = None, default: str = "interactive",
) -> str:
    """A request's class: the X-Sallama-Priority header; else the first rule on
    the client (header X-Sallama-Client, address, user agent); else a rule on the
    model, or the model's own ``priority`` setting; else the default."""
    if header and header.strip().lower() in PRIORITIES:
        return header.strip().lower()
    rules = list(rules)
    who = dict(client=client, addr=addr, user_agent=user_agent, model=model)
    for rule in rules:
        if rule.on_client and rule.matches(**who):
            return rule.priority
    for rule in rules:
        if not rule.on_client and rule.matches(**who):
            return rule.priority
    return model_priority or default


# ── admission ────────────────────────────────────────────────────────────────

_seq = itertools.count()


class PriorityGate:
    """At most ``capacity`` holders; waiters enter by class, then first come.

    A waiter that is cancelled (client gone) leaves the queue; one cancelled
    right after being let in gives its place back.
    """

    def __init__(self, capacity: int = 1):
        self.capacity = max(1, capacity)
        self.held = 0
        self._heap: list[tuple[int, int, asyncio.Future, str, float]] = []

    async def acquire(self, priority: str = "interactive") -> float:
        """Wait for a place; returns seconds waited."""
        if self.held < self.capacity and not self.waiting():
            self.held += 1
            return 0.0
        since = time.time()
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (rank(priority), next(_seq), fut, priority, since))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()  # let in, then cancelled: pass the place on
            else:
                fut.cancel()
                self._wake()
            raise
        return time.time() - since

    def release(self) -> None:
        self.held = max(0, self.held - 1)
        self._wake()

    def set_capacity(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self._wake()

    def _wake(self) -> None:
        while self._heap and self._heap[0][2].done():
            heapq.heappop(self._heap)
        while self.held < self.capacity and self._heap:
            *_, fut, _, _ = heapq.heappop(self._heap)
            if fut.done():
                continue
            self.held += 1
            fut.set_result(None)

    def waiting(self) -> list[tuple[str, float]]:
        """(class, since) of each waiter, in the order they will enter."""
        return [(p, since) for _, _, fut, p, since in sorted(self._heap, key=lambda e: e[:2]) if not fut.done()]


# ── memory ───────────────────────────────────────────────────────────────────

GB = 10**9
CUDA_CONTEXT = 350 * 2**20  # per GPU an engine uses
COMPUTE_BUFFER = 600 * 2**20  # scratch for one batch, roughly; measured values replace it
CONTEXT_BUFFER = 3072  # and it grows with the context: bytes per token (128k: 400 MB)
OFFLOAD_BUFFER = 400 * 2**20  # the larger batches used with experts in RAM (engine.OFFLOAD_ARGS)
# For a split over two GPUs, on each card (gemma4:26b, 2026-12-26): scratch,
# and what a draft model adds on the first and on the last, by the size of the
# batches: usual, or the larger ones used with experts in RAM.
SPLIT_BUFFER = {False: 300 * 2**20, True: 600 * 2**20}
SPLIT_DRAFT = {False: (300 * 2**20, 410 * 2**20), True: (750 * 2**20, 1140 * 2**20)}
_KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
             "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


def devices_of(device: str | None, n_gpus: int = 2) -> list[int]:
    """GPU indices from a device list like "CUDA0,CUDA1"; None means all,
    "cpu" none."""
    if not device:
        return list(range(n_gpus))
    if device.strip().lower() == "cpu":
        return []
    out = []
    for part in device.split(","):
        part = part.strip().upper().removeprefix("CUDA")
        if part.isdigit():
            out.append(int(part))
    return out or list(range(n_gpus))


def flag(args: list[str], name: str) -> str | None:
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def kv_bytes(meta: dict, ctx: int, parallel: int, extra_args: list[str], *, ubatch: int = 512,
             recurrent: frozenset[int] = frozenset()) -> int:
    """KV cache size on the GPU. Sliding-window layers keep only their window
    per sequence; layers that share another layer's KV, and ``recurrent``
    (state-space) ones, keep none."""
    arch = meta.get("general.architecture", "")

    def get(key, default=None):
        return meta.get(f"{arch}.{key}", default)

    layers = int(get("block_count") or 0)
    if not layers:
        return 0
    heads = get("attention.head_count_kv") or get("attention.head_count") or 1
    heads = list(heads) if isinstance(heads, list) else [int(heads)] * layers
    emb = int(get("embedding_length") or 0)
    n_head = int(get("attention.head_count") or 1)
    k_len = int(get("attention.key_length") or (emb // n_head if n_head else 0))
    v_len = int(get("attention.value_length") or k_len)
    k_swa = int(get("attention.key_length_swa") or k_len)
    v_swa = int(get("attention.value_length_swa") or v_len)
    window = int(get("attention.sliding_window") or 0)
    pattern = get("attention.sliding_window_pattern")
    if isinstance(pattern, list):
        swa = [bool(x) for x in pattern]
    elif window and isinstance(pattern, int) and pattern > 0:
        swa = [(i + 1) % pattern != 0 for i in range(layers)]
    else:
        swa = [False] * layers
    shared = int(get("attention.shared_kv_layers") or 0)
    k_type = (flag(extra_args, "--cache-type-k") or flag(extra_args, "-ctk") or "f16").lower()
    v_type = (flag(extra_args, "--cache-type-v") or flag(extra_args, "-ctv") or "f16").lower()
    kb, vb = _KV_BYTES.get(k_type, 2.0), _KV_BYTES.get(v_type, 2.0)
    total = 0.0
    for i in range(max(0, layers - shared)):
        if i in recurrent:
            continue
        h = heads[i % len(heads)]  # per-layer arrays; a shorter one repeats
        if window and swa[i % len(swa)]:
            cells = min(ctx, window * max(1, parallel) + ubatch)
            total += cells * h * (k_swa * kb + v_swa * vb)
        else:
            total += ctx * h * (k_len * kb + v_len * vb)
    return int(total)


def split_ratio(extra_args: list[str], devices: list[int], totals: dict[int, int]) -> dict[int, float]:
    """How weights spread over the GPUs: --tensor-split if given, else in
    proportion to each card's memory (llama-server's default)."""
    if len(devices) == 1:
        return {devices[0]: 1.0}
    raw = flag(extra_args, "--tensor-split") or flag(extra_args, "-ts")
    parts: list[float] = []
    if raw:
        try:
            parts = [float(x) for x in raw.replace("/", ",").split(",")]
        except ValueError:
            parts = []
    if len(parts) != len(devices) or sum(parts) <= 0:
        parts = [float(totals.get(d, 1) or 1) for d in devices]
    s = sum(parts)
    return {d: p / s for d, p in zip(devices, parts)}


def estimate_vram(
    meta: dict, *, weights: int, extras: int, ctx: int, parallel: int, extra_args: list[str],
    devices: list[int], totals: dict[int, int], embedding: bool = False,
    recurrent: frozenset[int] = frozenset(), offloading: bool = False,
) -> dict[int, int]:
    """Bytes needed on each GPU: weights (plus projector and draft model, less
    what stays in RAM) and KV split like llama-server splits layers, a CUDA
    context and compute buffer on each card."""
    kv = kv_bytes(meta, ctx, 1 if embedding else parallel, extra_args, ubatch=ctx if embedding else 512,
                  recurrent=recurrent)
    compute = COMPUTE_BUFFER + ctx * (4096 if embedding else CONTEXT_BUFFER)  # embeddings run a whole input per batch
    if offloading:
        compute += OFFLOAD_BUFFER
    ratio = split_ratio(extra_args, devices, totals)
    return {d: int((weights + extras + kv) * r + CUDA_CONTEXT + compute) for d, r in ratio.items()}


def estimate_split(
    meta: dict, *, layers: tuple[int, ...], experts: tuple[int, ...], output: int, image: int, draft: int,
    ctx: int, parallel: int, extra_args: list[str], devices: list[int], split: tuple[int, ...], cpu_moe: int = 0,
    recurrent: frozenset[int] = frozenset(),
) -> dict[int, int]:
    """``estimate_vram`` for a split sallama chooses, layer by layer: the
    experts left in RAM are those of the first layers, so they free the first
    GPU. ``image``: the image part, there too; ``draft``: the draft model's
    weights, with the output on the last GPU. Up to 0.4 GB above what
    gemma4:26b took in five splits, never below (2026-12-26)."""
    kv = kv_bytes(meta, ctx, parallel, extra_args, recurrent=recurrent) / max(1, len(layers))
    fixed = CUDA_CONTEXT + SPLIT_BUFFER[bool(cpu_moe)] + ctx * CONTEXT_BUFFER
    need = [float(fixed)] * len(devices)
    for i, d in enumerate(layer_devices(len(layers), split)):
        need[d] += layers[i] + kv - (experts[i] if i < min(cpu_moe, len(experts)) else 0)
    need[0] += image
    need[-1] += output + draft
    if draft:
        first, last = SPLIT_DRAFT[bool(cpu_moe)]
        need[0] += first
        need[-1] += last
    return {d: int(b) for d, b in zip(devices, need)}


# ── eviction ─────────────────────────────────────────────────────────────────

@dataclass
class Resident:
    """A loaded model, as the scheduler sees it."""

    name: str
    vram: dict[int, int]  # bytes per GPU index
    loaded_at: float
    last_used: float
    rate: float = 0.0  # requests per second, recent (exponentially weighted)
    top_priority: str = "batch"  # highest class it served recently
    reload_seconds: float = 5.0  # cost to bring it back: load + lost prompt caches
    pinned: bool = False
    busy: bool = False  # requests running or waiting, or a load/unload under way

    @property
    def gpus(self) -> set[int]:
        return set(self.vram)


def eviction_score(r: Resident, now: float) -> float:
    """Reload cost × how likely it is needed soon ÷ GB freed. Lowest goes first."""
    per_hour = r.rate * 3600
    recency = math.exp(-max(0.0, now - r.last_used) / 600)  # used a minute ago: still likely
    likely = (per_hour + 1 + 20 * recency) * WEIGHT.get(r.top_priority, 1.0)
    gb = max(sum(r.vram.values()) / GB, 0.1)
    return r.reload_seconds * likely / gb


@dataclass
class Choice:
    victims: list[str] = field(default_factory=list)
    enough: bool = True  # the victims make it fit (by estimate)
    blocked: list[str] = field(default_factory=list)  # would help, but busy/pinned/too new


def choose_victims(
    need: dict[int, int], free: dict[int, int], residents: Iterable[Resident], now: float, *,
    priority: str = "interactive", min_residency: float = 60.0,
) -> Choice:
    """Lowest-score models to unload until ``need`` fits in ``free`` on every
    GPU. Never a pinned or busy model; not one loaded less than
    ``min_residency`` ago unless the request outranks what it serves (no
    thrashing between two models of the same class)."""
    deficit = {d: need.get(d, 0) - free.get(d, 0) for d in need}
    if all(v <= 0 for v in deficit.values()):
        return Choice()
    choice = Choice()
    candidates = []
    for r in residents:
        if not (r.gpus & set(need)):
            continue
        young = now - r.loaded_at < min_residency and rank(priority) >= rank(r.top_priority)
        if r.pinned or r.busy or young:
            choice.blocked.append(r.name)
            continue
        candidates.append(r)
    candidates.sort(key=lambda r: (eviction_score(r, now), r.last_used))
    for r in candidates:
        if all(v <= 0 for v in deficit.values()):
            break
        if not any(deficit.get(d, 0) > 0 for d in r.gpus):
            continue
        choice.victims.append(r.name)
        for d, used in r.vram.items():
            if d in deficit:
                deficit[d] -= used
    choice.enough = all(v <= 0 for v in deficit.values())
    return choice
