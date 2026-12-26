"""Replay Ollama's request log through the M2 scheduler (PLAN.md §4, M2 exit).

1. Trace: from `journalctl -u ollama`, every request (start, duration, path)
   and every model load (time, model, from the weights' blob digest).
   Ollama's request lines do not name the model, so each request gets one:
   - embeddings → the embedding model loaded most recently;
   - /v1/systemone → the decision model loaded most recently;
   - chat and generate → the chat model whose load the request waited for,
     else the chat model loaded most recently.
   So two chat models used side by side (a helper next to the main model)
   count as one: the replay under-counts switching there, for both servers.
2. Simulation: the same scheduler code the server runs (``choose_victims``,
   placement, memory estimate or measurement, min residency, pins,
   keep_alive), on a virtual clock, with sallama's settings for each
   model. Engines are not started; a load takes no time.

Usage:
    uv run python bench/replay.py --since 2026-12-10 --until 2026-12-12T15:00
    uv run python bench/replay.py --trace trace.json --keep-alive 30m --pin qwen3-embedding:0.6b
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from sallama.config import load_settings, parse_keep_alive
from sallama.manager import ModelManager
from sallama.scheduler import Resident, choose_victims, devices_of
from sallama.store import MT_MODEL, Store

GIN = re.compile(r"^(\S+) .*\[GIN\] (\S+ - \S+) \| (\d+) \| +([\d.]+)(µs|ms|s|m) \| +(\S+) \| (\w+) +\"([^\"]+)\"")
LOAD = re.compile(r"^(\S+) \S+ ollama\[(\d+)\]: .*msg=\"starting llama-server\" cmd=\"\S+ --model \S+/blobs/(sha256-[0-9a-f]+)")
TEMPLATE = re.compile(r"msg=\"template selection\" model=registry\.ollama\.ai/(?:library/)?(\S+)")
PID = re.compile(r"^\S+ \S+ ollama\[(\d+)\]")
UNIT = {"µs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0}
EMBED = ("/api/embed", "/api/embeddings", "/v1/embeddings")
CHAT = ("/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions")
DECISION = ("/v1/systemone",)


def ts(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


# ── trace ────────────────────────────────────────────────────────────────────

def read_journal(since: str, until: str) -> list[str]:
    out = subprocess.run(["journalctl", "-u", "ollama", "--since", since, "--until", until, "--no-pager",
                          "-o", "short-iso"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def build_trace(lines: list[str], store: Store, manager: ModelManager) -> dict:
    by_digest = {}
    kinds = {}
    for m in store.list():
        if m.layer(MT_MODEL) is None:
            continue  # speech: no weights of its own, and never Ollama's
        by_digest[store.weights_path(m).name.replace("sha256:", "sha256-")] = m.name.display
        try:
            meta = manager.metadata(m)
            arch = meta.get("general.architecture", "")
            kinds[m.name.display] = ("embedding" if manager.kind(m) == "embedding" else
                                     "decision" if m.name.display.startswith(("d1-", "d3")) or arch == "systemone"
                                     else "chat")
        except Exception:
            kinds[m.name.display] = "chat"
    loads, requests, restarts = [], [], []
    last_pid = None
    pending = None  # a load whose blob is not in our store (an older build): named by the next template line
    for line in lines:
        if mp := PID.match(line):
            if mp.group(1) != last_pid:
                if last_pid is not None:
                    restarts.append(ts(line.split()[0]))
                last_pid = mp.group(1)
        if m := LOAD.match(line):
            name = by_digest.get(m.group(3))
            pending = None
            if name:
                loads.append({"at": ts(m.group(1)), "model": name, "kind": kinds.get(name, "chat")})
            else:
                pending = ts(m.group(1))
        elif (m := TEMPLATE.search(line)) and pending is not None:
            name = m.group(1)
            if name in kinds:
                loads.append({"at": pending, "model": name, "kind": kinds[name]})
            pending = None
        elif m := GIN.match(line):
            path = m.group(8).split("?")[0]
            if path not in EMBED + CHAT + DECISION:
                continue
            end = ts(m.group(1))
            dur = float(m.group(4)) * UNIT[m.group(5)]
            requests.append({"start": end - dur, "end": end, "path": path, "status": int(m.group(3))})
    loads.sort(key=lambda ld: ld["at"])
    # Give each request a model.
    by_kind = defaultdict(list)
    for ld in loads:
        by_kind[ld["kind"]].append(ld)
    starts = {k: [ld["at"] for ld in v] for k, v in by_kind.items()}
    unknown = 0
    for r in requests:
        kind = "embedding" if r["path"] in EMBED else "decision" if r["path"] in DECISION else "chat"
        lds, at = by_kind.get(kind, []), starts.get(kind, [])
        model = None
        i = bisect.bisect_right(at, r["end"]) - 1
        if i >= 0:
            # The load it waited for (inside the request), else the latest before it.
            model = lds[i]["model"]
        r["model"], r["kind"] = model, kind
        unknown += model is None
    loads.sort(key=lambda ld: ld["at"])
    requests = [r for r in requests if r["model"]]
    requests.sort(key=lambda r: r["start"])
    return {"loads": loads, "requests": requests, "restarts": restarts, "unassigned": unknown}


# ── simulation ───────────────────────────────────────────────────────────────

@dataclass
class Sim:
    vram: dict[int, int]
    loaded_at: float
    last_used: float
    spec: object
    ends: list[float] = field(default_factory=list)  # running requests
    rate: float = 0.0
    rate_at: float = 0.0
    top: str = "batch"
    top_at: float = 0.0
    keep_alive: float = 1800.0


def simulate(trace: dict, manager: ModelManager, *, keep_alive: float | None, pins: set[str],
             priority_of, totals: dict[int, int], others: dict[int, int], verbose: bool = False) -> dict:
    import math

    settings = manager.settings
    tau = 600.0
    gpus = [{"index": i, "total": t, "used": 0, "pids": {}} for i, t in totals.items()]
    loaded: dict[str, Sim] = {}
    loads = Counter()
    evictions = Counter()
    idle_unloads = 0
    waits: list[float] = []
    failures = []
    spills = 0
    log = []
    store = manager.store

    def ka_of(name):
        if name in pins:
            return -1.0
        if keep_alive is not None:
            return keep_alive
        return manager.default_keep_alive(store.get(name))

    def expire(now):
        nonlocal idle_unloads
        for name, s in list(loaded.items()):
            s.ends = [e for e in s.ends if e > now]
            if s.keep_alive >= 0 and not s.ends and s.last_used + s.keep_alive <= now:
                del loaded[name]
                idle_unloads += 1

    def residents(now, exclude):
        out = []
        for name, s in loaded.items():
            if name == exclude:
                continue
            busy = any(e > now for e in s.ends)
            rate = s.rate * math.exp(-(now - s.rate_at) / tau) if s.rate_at else 0.0
            top = s.top if now - s.top_at <= tau else "batch"
            size = sum(manager._file_size(p) for p in manager.weight_files(store.get(name)))
            out.append(Resident(name, s.vram, s.loaded_at, s.last_used, rate, top, 2.0 + size / 3e9,
                                pinned=name in pins, busy=busy))
        return out

    def free(now):
        used = defaultdict(int)
        for s in loaded.values():
            for d, b in s.vram.items():
                used[d] += b
        return {d: totals[d] - others.get(d, 0) - used[d] - 256 * 2**20 for d in totals}

    def load(name, now, prio):
        nonlocal spills
        model = store.get(name)
        spec = manager.spec(model)
        options = manager._placements(model, spec, gpus)
        first = None
        for option, auto in options:
            need = manager.estimate(model, option, gpus)
            choice = choose_victims(need, free(now), residents(now, name), now, priority=prio,
                                    min_residency=settings.scheduler.min_residency)
            if not choice.victims and choice.enough:
                first = (option, need, choice)
                break
            if first is None:
                first = (option, need, choice)
        option, need, choice = first
        for v in choice.victims:
            del loaded[v]
            evictions[v] += 1
            if verbose:
                log.append(f"{datetime.fromtimestamp(now):%m-%d %H:%M:%S} evict {v} for {name}")
        wait = 0.0
        if not choice.enough:
            # Busy or too-new models are in the way: the server waits (up to
            # load_wait) for them, then tries; a model larger than the cards
            # spills to RAM instead.
            spill = sum(need.values()) >= 0.8 * sum(totals[d] for d in need)
            if spill:
                spills += 1
            else:
                blockers = [loaded[b] for b in choice.blocked if b in loaded and b not in pins]
                ready = max([max(s.ends, default=now) for s in blockers] +
                            [s.loaded_at + settings.scheduler.min_residency for s in blockers] + [now])
                wait = ready - now
                if wait > settings.scheduler.load_wait:
                    failures.append((now, name, choice.blocked))
                    return None
                for b in choice.blocked:
                    if b in loaded and b not in pins:
                        del loaded[b]
                        evictions[b] += 1
                waits.append(wait)
                if verbose:
                    log.append(f"{datetime.fromtimestamp(now):%m-%d %H:%M:%S} {name} waits {wait:.1f}s for "
                               f"{', '.join(choice.blocked)} (busy or loaded < min_residency ago); loaded: "
                               f"{ {n: {d: round(b / 1e9, 1) for d, b in x.vram.items()} for n, x in loaded.items()} }, "
                               f"need {({d: round(b / 1e9, 1) for d, b in need.items()})} on {option.device}")
        sim = Sim(dict(need), now + wait, now + wait, option, keep_alive=ka_of(name))
        loaded[name] = sim
        loads[name] += 1
        if verbose:
            log.append(f"{datetime.fromtimestamp(now):%m-%d %H:%M:%S} load {name} on {option.device}")
        return sim

    for r in trace["requests"]:
        now = r["start"]
        expire(now)
        name = r["model"]
        prio = priority_of(r)
        s = loaded.get(name)
        if s is None:
            s = load(name, now, prio)
            if s is None:
                continue
        s.ends.append(max(r["end"], now))
        s.last_used = r["end"]
        s.keep_alive = ka_of(name)
        rate = s.rate * math.exp(-(now - s.rate_at) / tau) if s.rate_at else 0.0
        s.rate, s.rate_at = rate + 1 / tau, now
        if s.top_at == 0 or now - s.top_at > tau or ["speech", "interactive", "helper", "batch"].index(prio) <= \
                ["speech", "interactive", "helper", "batch"].index(s.top):
            s.top, s.top_at = prio, now
    return {
        "loads": sum(loads.values()), "loads_by_model": dict(loads.most_common()),
        "evictions": sum(evictions.values()), "evictions_by_model": dict(evictions.most_common()),
        "idle_unloads": idle_unloads, "failed_for_memory": len(failures), "failures": failures[:10],
        "waits": len(waits), "max_wait_s": round(max(waits, default=0), 1), "spill_loads": spills, "log": log,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-10")
    ap.add_argument("--until", default="2026-12-12T15:00")
    ap.add_argument("--trace", help="read/write the trace JSON here")
    ap.add_argument("--keep-alive", help="override every model's keep_alive (e.g. 5m, 30m)")
    ap.add_argument("--pin", action="append", default=[], help="pin this model (repeatable)")
    ap.add_argument("--embed-batch", action="store_true", help="embedding requests are class batch")
    ap.add_argument("--others-gb", type=float, default=0.0, help="GPU0 memory held by other programs")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    store = Store(settings.models_dir)
    manager = ModelManager(settings, store)
    if args.trace and not args.verbose and __import__("os").path.exists(args.trace):
        trace = json.load(open(args.trace))
    else:
        trace = build_trace(read_journal(args.since, args.until), store, manager)
        if args.trace:
            json.dump(trace, open(args.trace, "w"))
    ollama_loads = Counter(ld["model"] for ld in trace["loads"])
    after_restart = sum(1 for ld in trace["loads"] if any(0 <= ld["at"] - t < 120 for t in trace["restarts"]))
    reqs = trace["requests"]
    days = (reqs[-1]["end"] - reqs[0]["start"]) / 86400 if reqs else 0
    print(f"trace: {len(reqs)} requests over {days:.1f} days ({Counter(r['kind'] for r in reqs)}), "
          f"{trace['unassigned']} without a model; Ollama restarts: {len(trace['restarts'])}")
    print(f"ollama: {sum(ollama_loads.values())} loads ({after_restart} within 2 min of a restart): "
          f"{dict(ollama_loads.most_common())}")

    def priority_of(r):
        if args.embed_batch and r["kind"] == "embedding":
            return "batch"
        return settings.default_priority

    totals = {0: 16303 * 2**20, 1: 16311 * 2**20}
    ka = parse_keep_alive(args.keep_alive, 0) if args.keep_alive else None
    res = simulate(trace, manager, keep_alive=ka, pins=set(args.pin), priority_of=priority_of, totals=totals,
                   others={0: int(args.others_gb * 1e9)}, verbose=args.verbose)
    log = res.pop("log")
    print("sallama (simulated):", json.dumps(res, default=str))
    for line in log:
        print("  ", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
