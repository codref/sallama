"""Recent request and load events, for the UI's counters and per-model figures.

In memory only, last 15 minutes; history over days is Prometheus' job:
``totals`` keeps running counts since start for /metrics (metrics.py), and
``sink`` passes each event on to the request log (reqlog.py).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .scheduler import current_request

WINDOW = 15 * 60
# Upper bounds (seconds) of the request and queue-wait histograms.
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


def unload_reason(reason: str) -> str:
    """A small set of labels for /metrics ("evicted for gemma4:26b" -> evicted)."""
    for key in ("evicted", "idle", "keep_alive", "reload", "shutdown", "engine exited", "admin"):
        if reason.startswith(key):
            return key.replace(" ", "_")
    return "other"


@dataclass
class Totals:
    """Running counters since the server started, per label tuple."""

    requests: dict = field(default_factory=lambda: defaultdict(int))  # (model, priority, ok)
    request_seconds: dict = field(default_factory=lambda: defaultdict(float))  # model
    request_buckets: dict = field(default_factory=lambda: defaultdict(lambda: [0] * (len(BUCKETS) + 1)))
    wait_seconds: dict = field(default_factory=lambda: defaultdict(float))  # model
    wait_buckets: dict = field(default_factory=lambda: defaultdict(lambda: [0] * (len(BUCKETS) + 1)))
    prompt_tokens: dict = field(default_factory=lambda: defaultdict(int))
    cached_tokens: dict = field(default_factory=lambda: defaultdict(int))  # where known
    cache_known_prompt_tokens: dict = field(default_factory=lambda: defaultdict(int))
    gen_tokens: dict = field(default_factory=lambda: defaultdict(int))
    gen_seconds: dict = field(default_factory=lambda: defaultdict(float))
    restored_tokens: dict = field(default_factory=lambda: defaultdict(int))
    loads: dict = field(default_factory=lambda: defaultdict(int))  # (model, ok)
    load_seconds: dict = field(default_factory=lambda: defaultdict(float))  # model
    unloads: dict = field(default_factory=lambda: defaultdict(int))  # (model, reason)

    @staticmethod
    def _observe(buckets: list[int], value: float) -> None:
        for i, bound in enumerate(BUCKETS):
            if value <= bound:
                buckets[i] += 1
                return
        buckets[-1] += 1

    def add(self, e: "Event") -> None:
        m = e.model
        if e.kind == "request":
            self.requests[(m, e.priority or "", e.ok)] += 1
            self.request_seconds[m] += e.seconds
            self._observe(self.request_buckets[m], e.seconds)
            self.wait_seconds[m] += e.wait_s
            self._observe(self.wait_buckets[m], e.wait_s)
            self.prompt_tokens[m] += e.prompt_tokens
            if e.cached_tokens >= 0:
                self.cached_tokens[m] += e.cached_tokens
                self.cache_known_prompt_tokens[m] += e.prompt_tokens
            self.gen_tokens[m] += e.gen_tokens
            self.gen_seconds[m] += e.gen_ms / 1000
            self.restored_tokens[m] += e.restored
        elif e.kind == "load":
            self.loads[(m, e.ok)] += 1
            self.load_seconds[m] += e.seconds
        elif e.kind == "unload":
            self.unloads[(m, unload_reason(e.error))] += 1


@dataclass
class Event:
    at: float
    model: str
    kind: str  # "request", "load" or "unload"
    ok: bool = True
    seconds: float = 0.0  # load time, or request wall time
    prompt_tokens: int = 0
    cached_tokens: int = -1  # -1: unknown
    gen_tokens: int = 0
    gen_ms: float = 0.0
    error: str = ""  # failure, or why it was unloaded
    priority: str = ""
    client: str = ""
    wait_s: float = 0.0  # queued before it ran (load and slot)
    slot: int = -1  # engine slot (session affinity); -1 none
    restored: int = 0  # tokens of its parked cache restored before it ran
    prompt_ms: float = 0.0  # reading the part of the prompt that was not cached


@dataclass
class Stats:
    events: deque[Event] = field(default_factory=deque)
    totals: Totals = field(default_factory=Totals)
    sink: Callable[[Event], None] | None = None

    def add(self, event: Event) -> None:
        self.totals.add(event)
        if self.sink is not None:
            self.sink(event)
        self.events.append(event)
        cutoff = time.time() - WINDOW
        while self.events and self.events[0].at < cutoff:
            self.events.popleft()

    def request(self, model: str, *, ok: bool = True, seconds: float = 0.0, error: str = "",
                prompt_tokens: int = 0, cached_tokens: int = -1, gen_tokens: int = 0, gen_ms: float = 0.0,
                priority: str = "", client: str = "", wait_s: float = 0.0, prompt_ms: float = 0.0) -> None:
        info = current_request.get()
        slot, restored = -1, 0
        if info is not None:  # the HTTP request being served
            priority, client, wait_s = priority or info.priority, client or info.label, wait_s or info.wait_s
            slot = info.slot if info.slot is not None else -1
            restored = info.restored
        self.add(Event(time.time(), model, "request", ok, seconds, prompt_tokens, cached_tokens,
                       gen_tokens, gen_ms, error, priority, client, round(wait_s, 3), slot, restored, prompt_ms))

    def unload(self, model: str, reason: str) -> None:
        self.add(Event(time.time(), model, "unload", error=reason))

    def load(self, model: str, seconds: float, ok: bool = True, error: str = "") -> None:
        self.add(Event(time.time(), model, "load", ok, seconds, error=error))

    def summary(self, since: float = 300) -> dict:
        cutoff = time.time() - since
        recent = [e for e in self.events if e.at >= cutoff]
        reqs = [e for e in recent if e.kind == "request"]
        loads = [e for e in recent if e.kind == "load"]
        unloads = [e for e in recent if e.kind == "unload"]
        return {
            "window_s": since,
            "requests": len(reqs),
            "failed": sum(1 for e in reqs if not e.ok),
            "loads": len(loads),
            "load_seconds": round(sum(e.seconds for e in loads), 1),
            "failed_loads": sum(1 for e in loads if not e.ok),
            "unloads": len(unloads),
            "evictions": sum(1 for e in unloads if e.error.startswith("evicted")),
        }

    def per_model(self, model: str) -> dict:
        """Latest figures for one model: cache reuse and speed of recent requests."""
        reqs = [e for e in self.events if e.model == model and e.kind == "request" and e.ok]
        known = [e for e in reqs if e.cached_tokens >= 0 and e.prompt_tokens > 0][-10:]
        gen = [e for e in reqs if e.gen_tokens > 0 and e.gen_ms > 0][-10:]
        return {
            "requests": len(reqs),
            "reuse_pct": round(100 * sum(e.cached_tokens for e in known) / sum(e.prompt_tokens for e in known), 1)
            if known else None,
            "tok_s": round(1000 * sum(e.gen_tokens for e in gen) / sum(e.gen_ms for e in gen), 1) if gen else None,
            "last_at": reqs[-1].at if reqs else None,
        }

    def recent(self, limit: int = 50, kind: str | None = None) -> list[dict]:
        events = [e for e in self.events if kind is None or e.kind == kind]
        return [e.__dict__ for e in events[-limit:]]

    def max_prompt(self, model: str, since: float = WINDOW) -> int:
        """Largest recent prompt: what an unload without parking costs to rebuild."""
        cutoff = time.time() - since
        return max((e.prompt_tokens for e in self.events
                    if e.model == model and e.kind == "request" and e.at >= cutoff), default=0)
