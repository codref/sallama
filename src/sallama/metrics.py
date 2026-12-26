"""Prometheus metrics (M5): ``GET /metrics`` on the API port.

The terminal UI shows the present; Prometheus keeps the history (requests,
cache reuse, loads and evictions, queue waits, VRAM). Text exposition format
0.0.4, written by hand: no client library needed. Counters run from server
start (Prometheus handles restarts); gauges are read at scrape time.
Dashboard: deploy/monitoring/.
"""

from __future__ import annotations

import time
from collections import Counter

from .stats import BUCKETS

PREFIX = "sallama_"


def _esc(value) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _num(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(round(value, 6))
    return str(value)


class Writer:
    def __init__(self):
        self.lines: list[str] = []

    def family(self, name: str, kind: str, help_text: str, samples) -> None:
        """``samples``: iterable of (labels dict, value) or (suffix, labels, value)."""
        samples = list(samples)
        self.lines.append(f"# HELP {PREFIX}{name} {help_text}")
        self.lines.append(f"# TYPE {PREFIX}{name} {kind}")
        for sample in samples:
            suffix, labels, value = sample if len(sample) == 3 else ("", *sample)
            text = ",".join(f'{k}="{_esc(v)}"' for k, v in labels.items())
            self.lines.append(f"{PREFIX}{name}{suffix}{{{text}}} {_num(value)}" if text
                              else f"{PREFIX}{name}{suffix} {_num(value)}")

    def histogram(self, name: str, help_text: str, buckets: dict, sums: dict) -> None:
        samples = []
        for model, counts in buckets.items():
            running = 0
            for bound, count in zip([*BUCKETS, "+Inf"], counts):
                running += count
                samples.append(("_bucket", {"model": model, "le": bound}, running))
            samples.append(("_sum", {"model": model}, float(sums.get(model, 0.0))))
            samples.append(("_count", {"model": model}, running))
        self.family(name, "histogram", help_text, samples)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def render(manager, gpus: list[dict], ram: dict) -> str:
    w = Writer()
    t = manager.stats.totals
    now = time.time()

    w.family("start_time_seconds", "gauge", "When the server started (unix time).", [({}, manager.started_at)])

    # ── requests ─────────────────────────────────────────────────────────
    w.family("requests_total", "counter", "Requests served, by model, priority class and outcome.",
             [({"model": m, "priority": p, "status": "ok" if ok else "error"}, n)
              for (m, p, ok), n in sorted(t.requests.items(), key=str)])
    w.histogram("request_duration_seconds", "Wall time of requests (queue wait included).",
                t.request_buckets, t.request_seconds)
    w.histogram("queue_wait_seconds", "Time requests waited for a load and a slot.",
                t.wait_buckets, t.wait_seconds)
    for name, data, help_text in (
        ("prompt_tokens_total", t.prompt_tokens, "Prompt tokens of requests."),
        ("cached_tokens_total", t.cached_tokens, "Prompt tokens reused from the cache (where reported)."),
        ("cache_reported_prompt_tokens_total", t.cache_known_prompt_tokens,
         "Prompt tokens of requests that reported their cache use (denominator of reuse)."),
        ("generated_tokens_total", t.gen_tokens, "Tokens generated."),
        ("restored_tokens_total", t.restored_tokens, "Prompt tokens restored from parked caches."),
    ):
        w.family(name, "counter", help_text, [({"model": m}, v) for m, v in sorted(data.items())])
    w.family("generation_seconds_total", "counter", "Time spent generating (tokens/s = rate of tokens / this).",
             [({"model": m}, v) for m, v in sorted(t.gen_seconds.items())])

    # ── loads ────────────────────────────────────────────────────────────
    w.family("model_loads_total", "counter", "Model loads, by outcome.",
             [({"model": m, "status": "ok" if ok else "error"}, n) for (m, ok), n in sorted(t.loads.items(), key=str)])
    w.family("model_load_seconds_total", "counter", "Time spent loading models.",
             [({"model": m}, v) for m, v in sorted(t.load_seconds.items())])
    w.family("model_unloads_total", "counter", "Model unloads, by reason (evicted, idle, admin, ...).",
             [({"model": m, "reason": r}, n) for (m, r), n in sorted(t.unloads.items())])

    # ── speech placement (M4b) ───────────────────────────────────────────
    sc = getattr(manager, "speech_counters", {})
    w.family("speech_placement_total", "counter",
             "Speech placement events: cpu_fallback (ran on the CPU, not asked to), oom_retry (out of GPU "
             "memory, tried elsewhere), split_requests (long transcriptions run on several workers).",
             [({"event": e}, sc.get(e, 0)) for e in ("cpu_fallback", "oom_retry", "split_requests")])
    w.family("speech_chunks_total", "counter", "Pieces of split transcriptions.", [({}, sc.get("chunks", 0))])

    # ── memory layouts (M7) ──────────────────────────────────────────────
    if hasattr(manager, "offloaded_bytes"):
        running = manager.running()
        w.family("offloaded_bytes", "gauge", "Weights of loaded models that sallama keeps in RAM (experts).",
                 [({"model": i.key}, manager.offloaded_bytes(i)) for i in running])
        w.family("context_tokens", "gauge", "Context size of loaded models as they run now.",
                 [({"model": i.key}, i.spec.ctx_size) for i in running if i.spec.ctx_size])

    # ── memory congestion (M6) ───────────────────────────────────────────
    cg = getattr(manager, "congestion", None)
    if cg is not None:
        w.family("congestion_total", "counter",
                 "Memory congestion events, by model and reason (no_room, oom_retry, oom_failed, "
                 "load_wait_timeout, work_oom, partial_offload, thrash, evicted_for, cpu_fallback, offloaded, restored_full, "
                 "ctx_grown, ctx_refused).",
                 [({"model": m, "reason": r}, n) for (m, r), n in sorted(cg.totals.items()) if r != "estimate"])
        w.family("estimate_error_bytes", "gauge",
                 "Measured minus estimated GPU memory of each model's last load, per GPU (positive: "
                 "the estimate was low).",
                 [({"model": m, "gpu": g}, b) for (m, g), b in sorted(cg.estimate_error.items())])
        w.family("congestion_dropped_total", "counter", "Congestion events not written to disk.",
                 [({}, cg.dropped)])
        w.family("safety_margin_bytes", "gauge",
                 "GPU memory kept free beyond the estimate (adaptive: what recent estimates missed by).",
                 [({"gpu": g}, b) for g, b in sorted(manager.safety_margins(gpus).items())])
        w.family("breaker_state", "gauge",
                 "1 for each model instance whose circuit breaker is open or half-open (state label).",
                 [({"model": b.key, "state": b.current(now)}, 1) for b in sorted(
                     getattr(manager, "breakers", {}).values(), key=lambda b: b.key)])
        w.family("speech_work_reserved_bytes", "gauge",
                 "Working memory of running speech requests counted as taken but not used yet.",
                 [({"gpu": g}, b) for g, b in sorted(manager.outstanding_work(gpus).items())])

    # ── loaded models ────────────────────────────────────────────────────
    loaded, vram, inflight, queue, slot_tokens = [], [], [], [], []
    for item in manager.running():
        name = item.key
        loaded.append(({"model": name, "kind": item.spec.kind, "device": item.spec.device or "auto"}, 1))
        pid = item.engine.pid
        for g in gpus:
            if pid and pid in g.get("pids", {}):
                vram.append(({"model": name, "gpu": g["index"]}, g["pids"][pid]))
        inflight.append(({"model": name}, item.inflight))
        if item.slots:
            slot_tokens.append(({"model": name}, sum(max(0, s.tokens) for s in item.slots)))
    for key in sorted(set(manager._pending) | {i.model.name.display for i in manager.running()}):
        queue.append(({"model": key}, len(manager.queue(key))))
    w.family("model_loaded", "gauge", "1 for each loaded model.", loaded)
    w.family("model_vram_bytes", "gauge", "GPU memory of each loaded model's engine, per GPU.", vram)
    w.family("model_inflight", "gauge", "Requests running on the model.", inflight)
    w.family("model_queue_length", "gauge", "Requests waiting for the model (load or slot).", queue)
    w.family("model_slot_tokens", "gauge", "Tokens held in the model's slots (session affinity).", slot_tokens)

    warm = manager.warm_models()
    w.family("model_warm", "gauge", "1 for each unloaded model still in cool-down.", [({"model": m}, 1) for m in warm])
    w.family("weights_page_cache_ratio", "gauge", "Share of a model's weight files in the page cache.",
             [({"model": m}, r) for m, r in sorted(manager.residency.items()) if r is not None])
    parked_bytes, parked_slots = [], []
    for model in sorted(manager.parking.entries):
        s = manager.parking.summary(model) or {}
        parked_bytes.append(({"model": model}, int(s.get("bytes") or 0)))
        parked_slots.append(({"model": model}, int(s.get("slots") or 0)))
    w.family("parked_bytes", "gauge", "Size of parked prompt caches.", parked_bytes)
    w.family("parked_slots", "gauge", "Parked prompt caches (slots).", parked_slots)

    # ── better models (M9) ───────────────────────────────────────────────
    watch = getattr(manager, "watch", None)
    if watch is not None and watch.settings.watch.enabled:
        levels = Counter(x["level"] for x in watch.findings())
        w.family("better_models", "gauge", "Models the daily check found for us and nobody dismissed (level label).",
                 [({"level": level}, levels.get(level, 0)) for level in ("update", "better", "look")])
        w.family("watch_checked_timestamp_seconds", "gauge", "When the last check for better models ended.",
                 [({}, watch.state["at"])] if watch.state["at"] else [])

    # ── hardware ─────────────────────────────────────────────────────────
    w.family("gpu_memory_used_bytes", "gauge", "GPU memory used (all processes).",
             [({"gpu": g["index"], "name": g.get("name", "")}, g["used"]) for g in gpus])
    w.family("gpu_memory_total_bytes", "gauge", "GPU memory.",
             [({"gpu": g["index"], "name": g.get("name", "")}, g["total"]) for g in gpus])
    w.family("gpu_utilization_ratio", "gauge", "GPU utilisation (0-1).",
             [({"gpu": g["index"]}, (g.get("util") or 0) / 100) for g in gpus if g.get("util") is not None])
    w.family("gpu_temperature_celsius", "gauge", "GPU temperature.",
             [({"gpu": g["index"]}, g["temp"]) for g in gpus if g.get("temp") is not None])
    ours = {item.engine.pid for item in manager.running() if item.engine.pid}
    w.family("gpu_other_memory_bytes", "gauge", "GPU memory used by processes sallama did not start.",
             [({"gpu": g["index"]}, max(0, g["used"] - sum(b for p, b in g.get("pids", {}).items() if p in ours)))
              for g in gpus])
    w.family("ram_total_bytes", "gauge", "Host memory.", [({}, ram.get("total", 0))] if ram else [])
    w.family("ram_available_bytes", "gauge", "Host memory available.", [({}, ram.get("available", 0))] if ram else [])
    w.family("scrape_timestamp_seconds", "gauge", "When these figures were read.", [({}, now)])
    return w.text()
