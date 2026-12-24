"""Memory congestion events (M6 phase 1, PLAN.md §8).

Every time a model meets the limits of GPU memory the scheduler records why:
what it needed and what was free per GPU at the moment it decided, what it
unloaded, what stood in the way, and how much memory processes sallama did
not start were holding. The point is to tell the causes apart (a wrong
estimate, speech work growing, an outside process, two models that cannot
both fit) before tuning anything.

Reasons:
- ``no_room``: by estimate the model does not fit even after the evictions
  allowed; the load is tried anyway.
- ``oom_retry``: the engine ran out of memory at load although the estimate
  said it fits; one more model was unloaded (or the load waited) and retried.
- ``oom_failed``: the load gave up: nothing left to unload or wait for.
- ``load_wait_timeout``: the load gave up after ``load_wait`` waiting for
  busy models.
- ``work_oom``: a speech request ran out of memory while it worked (its
  working memory grew after the load).
- ``partial_offload``: the engine loaded, but put layers in RAM to fit
  (llama-server ``--fit``), so it runs slow; not when the model is larger
  than its cards anyway.
- ``thrash``: two models evicting each other: A unloaded for B, then A
  loaded again and B unloaded for it, within the cool-down.
- ``evicted_for``: a model unloaded to make room (normal; never counted as
  a failure).
- ``cpu_fallback``: a speech request ran on the CPU for lack of GPU memory.
- ``estimate``: not congestion: what a load was estimated to need and what
  it measured, per GPU. Their difference says whether estimates are wrong.
- ``refused``: a request got 503 because the model's circuit breaker was
  open (never counted as a failure, so client retries do not keep it open).
- ``breaker``: the breaker opened, closed, or went half-open (``detail``).
- ``substituted``, ``demoted_cpu``: ladder steps taken instead of loading.
- ``offloaded``: loaded with some experts in RAM rather than unload a model
  in use (M7); ``restored_full``: moved back to the GPU when there was room.
- ``ctx_grown``: reloaded with a larger context for a request that needed it;
  ``ctx_refused``: it needed more than the model can have here.

``Breaker``: per model instance, failed loads (``FAILURES``) within a window
open it; while open no memory is touched and requests are refused, except
ones of a higher class than every failure that opened it (they go through as
probes). After the cool-down the first request is a half-open probe:
success closes it, failure opens it again for twice as long.

Events go to memory (recent ones) and to a JSONL file per day in
``home/congestion/``, kept ``congestion_log_days`` days and at most
``MAX_FILE_BYTES`` a day, so history survives restarts.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

REASONS = ("no_room", "oom_retry", "oom_failed", "load_wait_timeout", "work_oom", "partial_offload",
           "thrash", "evicted_for", "cpu_fallback", "estimate", "refused", "breaker", "substituted",
           "demoted_cpu", "offloaded", "restored_full", "ctx_grown", "ctx_refused")
# Failures: what a circuit breaker will count (phase 3).
FAILURES = ("oom_failed", "load_wait_timeout")
RECENT = 2000
MAX_FILE_BYTES = 50 * 10**6
GB = 10**9


@dataclass
class Event:
    at: float
    model: str
    reason: str
    priority: str = ""
    client: str = ""
    device: str = ""  # placement tried ("CUDA0", "cpu", "" for all GPUs)
    need: dict[int, int] = field(default_factory=dict)  # bytes per GPU, at decision time
    free: dict[int, int] = field(default_factory=dict)
    other: dict[int, int] = field(default_factory=dict)  # held by processes sallama did not start
    free_at_failure: dict[int, int] = field(default_factory=dict)  # free per GPU when the engine failed
    reserved: dict[int, int] = field(default_factory=dict)  # speech working memory counted as taken
    victims: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)  # in the way but kept (pinned, busy, too new)
    partner: str = ""  # evicted_for: the model it made room for; thrash: the other model
    measured: dict[int, int] = field(default_factory=dict)  # estimate: what the load really took
    detail: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in ("", [], {}, None) or k in ("at", "model", "reason")}

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        kw = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        for k in ("need", "free", "other", "free_at_failure", "reserved", "measured"):
            if k in kw:
                kw[k] = {int(g): int(b) for g, b in kw[k].items()}
        return cls(**kw)


class CongestionLog:
    def __init__(self, folder: Path, keep_days: int = 14):
        self.folder = folder
        self.keep_days = keep_days
        self.recent: deque[Event] = deque(maxlen=RECENT)
        self.totals: dict[tuple[str, str], int] = defaultdict(int)  # (model, reason) since start
        self.estimate_error: dict[tuple[str, int], int] = {}  # (model, gpu): measured - estimate, last load
        self.dropped = 0  # events not written (file cap, disk errors)
        self._pruned_day = ""
        # The last day back from disk, so what depends on recent events (the
        # adaptive safety margin) survives a restart.
        for e in self.history(time.time() - 86400):
            self.recent.append(e)

    def estimate_errors(self, gpu: int, since: float, limit: int) -> list[int]:
        """How much the last ``limit`` estimates on ``gpu`` were low (bytes,
        0 when they were high enough), newest last; models that spill to RAM
        by design left out."""
        out = []
        for e in reversed(self.recent):
            if e.at < since or len(out) >= limit:
                break
            if e.reason == "estimate" and gpu in e.measured and not e.detail:
                out.append(max(0, e.measured[gpu] - e.need.get(gpu, 0)))
        return out[::-1]

    # ── writing ──────────────────────────────────────────────────────────
    def record(self, event: Event) -> Event:
        self.recent.append(event)
        self.totals[(event.model, event.reason)] += 1
        if event.reason == "estimate":
            for gpu, used in event.measured.items():
                self.estimate_error[(event.model, gpu)] = used - event.need.get(gpu, 0)
        if event.reason != "estimate" or any(
                abs(event.measured.get(g, 0) - event.need.get(g, 0)) >= 256 * 2**20
                for g in {*event.need, *event.measured}):
            log.info("congestion: %s %s%s", event.reason, event.model,
                     f" ({event.detail})" if event.detail else "")
        self._write(event)
        return event

    def add(self, model: str, reason: str, **fields) -> Event:
        return self.record(Event(time.time(), model, reason, **fields))

    def _path(self, day: str) -> Path:
        return self.folder / f"congestion-{day}.jsonl"

    def _write(self, event: Event) -> None:
        day = time.strftime("%Y%m%d", time.localtime(event.at))
        path = self._path(day)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size >= MAX_FILE_BYTES:
                self.dropped += 1
                return
            with open(path, "a") as f:
                f.write(json.dumps(event.as_dict(), separators=(",", ":")) + "\n")
        except OSError as exc:
            self.dropped += 1
            log.warning("cannot write congestion log: %s", exc)
            return
        if day != self._pruned_day:
            self._pruned_day = day
            self.prune()

    def prune(self, now: float | None = None) -> None:
        """Remove day files older than ``keep_days``."""
        cutoff = time.strftime("%Y%m%d", time.localtime((now or time.time()) - self.keep_days * 86400))
        for path in self.folder.glob("congestion-*.jsonl"):
            day = path.stem.removeprefix("congestion-")
            if day < cutoff:
                try:
                    os.remove(path)
                except OSError:
                    pass

    # ── reading ──────────────────────────────────────────────────────────
    def history(self, since: float, model: str | None = None) -> list[Event]:
        """Events newer than ``since`` (unix time), from the day files, oldest first."""
        first = time.strftime("%Y%m%d", time.localtime(since))
        out: list[Event] = []
        for path in sorted(self.folder.glob("congestion-*.jsonl")):
            if path.stem.removeprefix("congestion-") < first:
                continue
            try:
                lines = path.read_text().splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    e = Event.from_dict(json.loads(line))
                except (ValueError, TypeError):
                    continue
                if e.at >= since and (model is None or e.model == model):
                    out.append(e)
        return out

    def summary(self, since: float, model: str | None = None, recent: int = 50) -> dict:
        events = self.history(since, model)
        per: dict[str, dict] = {}
        for e in events:
            m = per.setdefault(e.model, {"model": e.model, "counts": defaultdict(int), "last_at": 0.0,
                                         "clients": defaultdict(int), "partners": defaultdict(int),
                                         "estimate_error": {}})
            m["counts"][e.reason] += 1
            if e.reason != "estimate":
                m["last_at"] = max(m["last_at"], e.at)
                if e.client:
                    m["clients"][e.client] += 1
            if e.partner and e.reason in ("thrash", "evicted_for"):
                m["partners"][e.partner] += 1
            if e.reason == "estimate":
                m["estimate_error"] = {g: e.measured.get(g, 0) - e.need.get(g, 0)
                                       for g in sorted({*e.need, *e.measured})}
        models = []
        for m in per.values():
            m["counts"] = dict(m["counts"])
            m["clients"] = dict(sorted(m["clients"].items(), key=lambda kv: -kv[1]))
            m["partners"] = dict(sorted(m["partners"].items(), key=lambda kv: -kv[1]))
            m["failures"] = sum(m["counts"].get(r, 0) for r in FAILURES)
            models.append(m)
        models.sort(key=lambda m: (-m["failures"], -sum(n for r, n in m["counts"].items() if r != "estimate")))
        return {
            "since": since,
            "models": models,
            "recent": [e.as_dict() for e in events if e.reason != "estimate"][-recent:],
            "recommendations": recommend(events),
            "dropped": self.dropped,
        }


BREAKER_MAX_COOLDOWN = 3600.0


@dataclass
class Breaker:
    key: str
    state: str = "closed"  # closed, open, half_open
    failures: deque = field(default_factory=deque)  # (at, priority) of failed loads in the window
    opened_at: float = 0.0
    until: float = 0.0
    trips: int = 0  # times opened since it last closed
    top: str = "batch"  # highest class among the failures that opened it
    probing: bool = False
    reason: str = ""  # last failure

    def as_dict(self, now: float) -> dict:
        return {"model": self.key, "state": self.current(now), "trips": self.trips, "top": self.top,
                "failures": len(self.failures), "retry_after": max(0.0, round(self.until - now, 1))
                if self.state == "open" else 0.0, "opened_at": self.opened_at or None, "reason": self.reason}

    def current(self, now: float) -> str:
        return "half_open" if self.state == "open" and now >= self.until else self.state


def _gb(b: float) -> str:
    return f"{b / GB:.1f} GB"


def recommend(events: list[Event]) -> list[dict]:
    """Plain-language hints from a window of events, most pressing first."""
    out: list[dict] = []
    by: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        by[e.reason].append(e)

    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for e in by["thrash"]:
        pairs[tuple(sorted((e.model, e.partner)))] += 1
    for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if n >= 2:
            out.append({"model": a, "kind": "thrash", "count": n,
                        "text": f"{a} and {b} evicted each other {n} times: they do not fit together. "
                                f"Pin one, give one its own device, or raise min_residency."})

    ooms: dict[str, list[Event]] = defaultdict(list)
    for e in by["oom_retry"] + by["oom_failed"] + by["load_wait_timeout"]:
        ooms[e.model].append(e)
    errors: dict[str, int] = {}
    for e in by["estimate"]:
        errors[e.model] = max((e.measured.get(g, 0) - e.need.get(g, 0) for g in e.measured), default=0)
    for model, evs in sorted(ooms.items(), key=lambda kv: -len(kv[1])):
        if len(evs) < 2:
            continue
        clients = defaultdict(int)
        for e in evs:
            if e.client:
                clients[e.client] += 1
        who = ""
        if clients:
            top, n = max(clients.items(), key=lambda kv: kv[1])
            who = f", {n} from client {top}"
        text = f"{model} ran out of GPU memory {len(evs)} times{who}."
        other = max((max(e.other.values(), default=0) for e in evs), default=0)
        # Free memory the decision saw minus what was free when the engine
        # failed: memory taken while it loaded (or a reading out of date).
        drop = max((e.free[g] - e.free_at_failure[g] for e in evs for g in e.free if g in e.free_at_failure),
                   default=0)
        if errors.get(model, 0) >= 512 * 2**20:
            text += f" Its estimate was {_gb(errors[model])} low; the measurement now replaces it."
        elif drop >= 512 * 2**20:
            text += f" Free memory fell by up to {_gb(drop)} between the decision and the load: another " \
                    f"process took it, or the reading was out of date."
        elif other >= GB:
            text += f" Processes outside sallama held up to {_gb(other)} at those moments."
        failures = sum(1 for e in evs if e.reason in FAILURES)
        if failures:
            text += f" {failures} load(s) failed: consider device cpu for it, a smaller ctx_size, or pinning " \
                    f"what it competes with elsewhere."
        out.append({"model": model, "kind": "oom", "count": len(evs), "text": text})

    refused: dict[str, int] = defaultdict(int)
    for e in by["refused"]:
        refused[e.model] += 1
    for model, n in sorted(refused.items(), key=lambda kv: -kv[1]):
        out.append({"model": model, "kind": "refused", "count": n,
                    "text": f"{model} refused {n} request(s) while its circuit breaker was open: it keeps "
                            f"failing to load. Give it a device of its own, a smaller ctx_size, or move the "
                            f"clients that ask for it to a model that fits."})

    work: dict[str, int] = defaultdict(int)
    for e in by["work_oom"]:
        work[e.model] += 1
    for model, n in sorted(work.items(), key=lambda kv: -kv[1]):
        out.append({"model": model, "kind": "work_oom", "count": n,
                    "text": f"{model} ran out of memory {n} times while working (long audio): its working "
                            f"memory grows after load. Route long audio to the CPU or give it a GPU of its own."})

    offload: dict[str, list[Event]] = defaultdict(list)
    for e in by["partial_offload"]:
        offload[e.model].append(e)
    for model, evs in offload.items():
        e = evs[-1]
        out.append({"model": model, "kind": "partial_offload", "count": len(evs),
                    "text": f"{model} loaded with layers in RAM ({e.detail}): it runs slow. Lower its ctx_size "
                            f"or parallel, or give it a GPU with more room."})
    return out
