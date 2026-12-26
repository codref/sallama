"""Offline tuner (M8 phase 4, PLAN.md §8): which scheduler settings would have
served the logged requests with less waiting?

Once a night, when nobody is asking, the server hands the request log to a
process of its own (``python -m sallama.tuner``, lowest CPU priority: a
request never waits for it). It replays the log through ``Simulator``, a model
of the scheduler built on the same decisions the server uses
(``choose_victims``, ``eviction_score``), and searches ``KNOBS``.

What a setting costs is the time requests lose to it, weighted by class: loads,
prompts read again because their cache was gone, slower writing with experts in
RAM, waiting for busy models; plus a little for memory held (``HOLD_S``), or
"never unload" would always win.

Four guards against believing a simulation too much:

- settings are searched on the older days and must also win on the latest;
- they must win without their best day too: in the logs of 2026-12-14 to 24
  one busy hour made ``keep_alive`` 10 minutes look like 60 s saved a day;
- with the settings in use the simulator must load models about as often as
  the server really did (``faithful``), else it says nothing;
- a change is replayed again on the days that followed it, against the values
  it replaced, and undone when it did not help (``judge``).

Not simulated: models that shrink to make room for another one (the simulator
unloads them), out-of-memory errors, substitutes and the CPU step.

Not searched: parking and slots (learn.py has a rule for each, fed by
measurements), ``cooldown`` (longer is always better here: its price, RAM, is
not in the log) and anything set by hand.
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from .layout import UPGRADE_SHARE
from .scheduler import WEIGHT, Resident, choose_victims

MIN = 60.0
# In the order they are searched. The value in use is always tried too.
KNOBS = {
    "keep_alive": (5 * MIN, 10 * MIN, 20 * MIN, 30 * MIN, 45 * MIN, 60 * MIN, 90 * MIN, 120 * MIN, 180 * MIN),
    "min_residency": (0.0, 15.0, 30.0, 60.0, 120.0, 300.0),
    "offload_protect": (2 * MIN, 5 * MIN, 10 * MIN, 20 * MIN, 30 * MIN),
}
MIN_REQUESTS, MIN_DAYS = 200, 4.0  # of log, before it says anything
JUDGED_SHARE = 0.3  # the latest part of the log: not searched, only judged on
MIN_GAIN, MIN_GAIN_S = 0.05, 20.0  # of the cost, and seconds a day: less is not worth a change
FAITHFUL, FAITHFUL_N = 0.35, 5  # simulated loads may differ from the real ones by this share, or this many
JUDGE_DAYS, JUDGE_REQUESTS = 3.0, 100  # after a change, before it is judged
GIVE_UP_DAYS = 14.0  # a change nobody could judge for so long is undone
HOLD_S = 0.1  # seconds of waiting that a GB held for an hour is worth (10 GB for an hour: one second)
RESTORE_S = 0.15  # a parked cache put back
OFFLOAD_SLOW = 1.8  # all experts in RAM: so much slower on top (gemma4:26b: 2.4-2.8x), until measured
MIN_SPEED = 5  # requests in each layout, for that to be measured
SAFETY = 256 * 2**20
UPGRADE_IDLE = 60.0  # both as in manager.py
TAU = 600.0  # as in manager.py


@dataclass
class Request:
    start: float
    model: str  # instance key
    prio: str
    session: str
    engine_s: float  # reading and writing, had its cache been there
    write_s: float
    prompt: int
    warm: int  # tokens a cache in place saves
    written: int
    moe: int  # experts in RAM when it ran
    after: int = -1  # the request before it from the same conversation or client, answered when it came


@dataclass
class Facts:
    """What the simulator knows of a model."""

    options: list[dict]  # GPU -> bytes, by placement, the preferred first; [{}]: on the CPU
    layouts: list[tuple[int, dict]] = field(default_factory=list)  # (layers of experts in RAM, GPU -> bytes), best first
    layers: int = 0  # with experts
    contexts: list[tuple[int, int]] = field(default_factory=list)  # (tokens, bytes more than the default)
    ctx: int = 0
    size: int = 0
    pinned: bool = False
    keep_alive: float | None = None  # its own; None: the setting being tuned
    load_s: float = 3.0
    read_s: float = 0.0005  # per token
    slow: float = OFFLOAD_SLOW


@dataclass
class Job:
    requests: list[Request]
    cuts: list[tuple[float, str]]  # unloaded whatever the settings (shutdown, by hand)
    facts: dict[str, Facts]
    totals: dict[int, int]  # GPU -> bytes sallama may use
    loads: dict[str, int]  # model -> real loads
    knobs: dict[str, float]

    @property
    def days(self) -> float:
        return (self.requests[-1].start - self.requests[0].start) / 86400 if self.requests else 0.0

    def part(self, since: float, until: float) -> "Job":
        first = bisect.bisect_left(self.requests, since, key=lambda r: r.start)
        last = bisect.bisect_left(self.requests, until, key=lambda r: r.start)
        return Job([replace(r, after=r.after - first if r.after >= first else -1) for r in self.requests[first:last]],
                   [c for c in self.cuts if since <= c[0] < until], self.facts, self.totals, {}, self.knobs)


@dataclass
class Seat:
    """A loaded model in the simulation."""

    vram: dict[int, int]
    at: float
    moe: int
    ctx: int
    stay: int  # which of its stays in memory this is
    last: float
    ends: list[float] = field(default_factory=list)
    rate: float = 0.0
    rate_at: float = 0.0
    top: str = "batch"
    top_at: float = 0.0


@dataclass
class Result:
    cost: float = 0.0  # weighted seconds, memory held included
    parts: dict = field(default_factory=lambda: defaultdict(float))  # load, read, write, wait, held: seconds
    loads: Counter = field(default_factory=Counter)


class Simulator:
    def __init__(self, job: Job, knobs: dict[str, float]):
        self.job, self.knobs = job, {**job.knobs, **knobs}
        self.loaded: dict[str, Seat] = {}
        self.left: dict[tuple[str, int], float] = {}  # (model, stay) -> when it was unloaded
        self.caches: dict[tuple[str, str], tuple[int, int]] = {}  # (model, session) -> (stay, tokens)
        self.stays: Counter = Counter()
        self.out = Result()

    def run(self) -> Result:
        cuts, i, requests = self.job.cuts, 0, self.job.requests
        # A client that waits for its answers asks later when they come later:
        # without this one long wait would be paid by all that follows it.
        due = [(r.start, n) for n, r in enumerate(requests)]  # sorted: a heap
        when, ended, now = {}, {}, 0.0
        while due:
            now, n = heapq.heappop(due)
            r = requests[n]
            if r.after >= 0:
                ready = ended.get(r.after, when.get(r.after, now) + 0.001)
                if ready > now:
                    when[n] = ready
                    heapq.heappush(due, (ready, n))
                    continue
            while i < len(cuts) and cuts[i][0] <= now:
                self._expire(cuts[i][0])
                self._drop(cuts[i][1], cuts[i][0])
                i += 1
            self._expire(now)
            ended[n] = self._serve(r, now)
        if requests:
            end = max(now, requests[-1].start)
            self._expire(end)
            for name in list(self.loaded):
                self._drop(name, end)
        self.out.cost = sum(v for k, v in self.out.parts.items() if k.startswith("w_")) + self.out.parts["held"]
        return self.out

    def _pay(self, what: str, seconds: float, prio: str) -> None:
        self.out.parts[what] += seconds
        self.out.parts["w_" + what] += seconds * WEIGHT.get(prio, 4.0) / WEIGHT["interactive"]

    def _drop(self, name: str, now: float) -> None:
        seat = self.loaded.pop(name, None)
        if seat is None:
            return
        self.left[(name, seat.stay)] = now
        if not self.job.facts[name].pinned:
            self.out.parts["held"] += HOLD_S * sum(seat.vram.values()) / 1e9 * max(0.0, now - seat.at) / 3600

    def _expire(self, now: float) -> None:
        for name, seat in list(self.loaded.items()):
            if seat.ends:
                seat.ends = [e for e in seat.ends if e > now]
            facts = self.job.facts[name]
            keep = facts.keep_alive if facts.keep_alive is not None else self.knobs["keep_alive"]
            if facts.pinned or keep < 0 or seat.ends:
                continue
            if seat.last + keep <= now:
                self._drop(name, seat.last + keep)

    def _residents(self, now: float, but: str) -> list[Resident]:
        out = []
        for name, s in self.loaded.items():
            if name == but or not s.vram:
                continue
            f = self.job.facts[name]
            out.append(Resident(
                name, s.vram, s.at, s.last, s.rate * math.exp(-(now - s.rate_at) / TAU) if s.rate_at else 0.0,
                s.top if now - s.top_at <= TAU else "batch", f.load_s, pinned=f.pinned, busy=bool(s.ends)))
        return out

    def _place(self, r: Request, now: float, ctx: int, more: int) -> tuple[Seat, float]:
        """Where the model goes, as ``manager._make_room`` would choose: (seat, seconds waited)."""
        facts = self.job.facts[r.model]
        self.stays[r.model] += 1
        stay = self.stays[r.model]

        def seat(need: dict, moe: int, at: float) -> Seat:
            return Seat(dict(need), at, moe, ctx, stay, at)

        def grown(need: dict) -> dict:
            return {d: b + more // len(need) for d, b in need.items()}

        options = [grown(o) for o in facts.options]
        if not options or not options[0]:
            return seat({}, 0, now), 0.0
        free = {d: t - SAFETY - sum(s.vram.get(d, 0) for s in self.loaded.values())
                for d, t in self.job.totals.items()}
        residents = self._residents(now, r.model)
        first = None
        for need in options:
            choice = choose_victims(need, free, residents, now, priority=r.prio,
                                    min_residency=self.knobs["min_residency"])
            if choice.enough and not choice.victims:
                return seat(need, 0, now), 0.0
            first = first or (need, choice)
        need, choice = first
        protect = self.knobs["offload_protect"]
        in_use = any(x.name in choice.victims and now - x.last_used < protect for x in residents)
        if facts.layouts and (in_use or not choice.enough):
            idle = [x for x in residents if not (x.pinned or x.busy) and now - x.last_used >= protect
                    and now - x.loaded_at >= self.knobs["min_residency"]]
            for moe, small in facts.layouts:  # the best first
                small = grown(small)
                c = choose_victims(small, free, idle, now, priority=r.prio,
                                   min_residency=self.knobs["min_residency"])
                if c.enough:
                    for v in c.victims:
                        self._drop(v, now)
                    return seat(small, moe, now), 0.0
        for v in choice.victims:
            self._drop(v, now)
        wait = 0.0
        if not choice.enough:  # busy or just loaded models are in the way: it waits for them
            for name in choice.blocked:
                s = self.loaded.get(name)
                if s is None or self.job.facts[name].pinned:
                    continue
                wait = max(wait, max(s.ends, default=now) - now, s.at + self.knobs["min_residency"] - now)
                self._drop(name, now + max(0.0, wait))
        return seat(need, 0, now + wait), wait

    def _move_back(self, name: str, s: Seat, now: float) -> None:
        """A model partly in RAM went back to the GPU while nobody used it, or
        between two requests when it gains much, if there was room
        (``manager._restore_full``)."""
        protect, facts = self.knobs["offload_protect"], self.job.facts[name]
        if s.moe >= UPGRADE_SHARE * facts.layers and now - s.last < UPGRADE_IDLE:
            if now < s.at + protect:
                return
            at = now
        else:
            at = max(s.last + UPGRADE_IDLE, s.at + protect)
            if s.ends or at > now or at >= s.last + protect:
                return
        more = next((extra for tokens, extra in facts.contexts if tokens == s.ctx), 0)
        for option in [*facts.options, *(o for moe, o in facts.layouts if not moe)]:
            need = {d: b + more // len(option) for d, b in option.items()}
            if all(b <= self.job.totals.get(d, 0) - SAFETY - sum(
                    o.vram.get(d, 0) for n, o in self.loaded.items() if n != name) for d, b in need.items()):
                s.vram, s.moe, s.at = need, 0, at
                return

    def _serve(self, r: Request, now: float) -> float:
        """When it is answered."""
        facts, name = self.job.facts[r.model], r.model
        ctx, more = facts.ctx, 0
        for tokens, extra in facts.contexts:  # the smallest that holds it
            if r.prompt + r.written <= tokens:
                ctx, more = tokens, extra
                break
        s, waited = self.loaded.get(name), 0.0
        if s is not None and s.moe:
            self._move_back(name, s, now)
        if s is not None and ctx > s.ctx and s.vram:
            waited = max(0.0, max(s.ends, default=now) - now)
            self._drop(name, now + waited)
            s = None
        if s is None:
            s, wait = self._place(r, now, ctx, more)
            waited += wait
            self.loaded[name] = s
            self.out.loads[name] += 1
            self._pay("load", facts.load_s, r.prio)
            waited_load = facts.load_s
        else:  # it may still be loading, for another request
            waited_load = max(0.0, s.at + facts.load_s - now)
            if waited_load:
                self._pay("load", waited_load, r.prio)
        if waited:
            self._pay("wait", waited, r.prio)
        extra = 0.0
        if r.session:
            stay, held = self.caches.get((name, r.session), (0, 0))
            if stay and stay != s.stay and r.warm:
                gone = now - self.left.get((name, stay), 0.0)
                extra = RESTORE_S if gone <= self.knobs["cooldown"] and held >= self.knobs["park_min_tokens"] \
                    else min(held, r.warm) * facts.read_s
                self._pay("read", extra, r.prio)
            self.caches[(name, r.session)] = (s.stay, r.prompt + r.written)
        slower = 0.0
        if facts.layers and s.moe != r.moe:
            ratio = (1 + facts.slow * s.moe / facts.layers) / (1 + facts.slow * r.moe / facts.layers)
            slower = r.write_s * (ratio - 1)
            self._pay("write", slower, r.prio)  # less than nothing when it ran with experts in RAM and now does not
        end = now + waited + waited_load + extra + max(0.0, r.engine_s + slower)
        s.ends.append(end)
        s.last = max(s.last, end)
        s.rate = (s.rate * math.exp(-(now - s.rate_at) / TAU) if s.rate_at else 0.0) + 1 / TAU
        s.rate_at = now
        if now - s.top_at > TAU or WEIGHT.get(r.prio, 4.0) >= WEIGHT.get(s.top, 1.0):
            s.top, s.top_at = r.prio, now
        return end


def chain(requests: list[Request], who: list[str]) -> None:
    """Fill in ``after``. ``who``: conversation, or client and model."""
    ended: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for n, (r, key) in enumerate(zip(requests, who)):
        done = [(end, i) for end, i in ended[key] if end <= r.start + 0.05]
        r.after = max(done)[1] if done else -1
        running = [e for e in ended[key] if e[0] > r.start + 0.05]
        ended[key] = [*([max(done)] if done else []), *running, (r.start + r.engine_s, n)]


def cost(job: Job, knobs: dict[str, float]) -> float:
    return Simulator(job, knobs).run().cost


def faithful(job: Job) -> tuple[bool, int, int]:
    """(does it load models about as often as the server did, simulated, real)."""
    free = {n for n, f in job.facts.items() if not f.pinned}
    simulated = sum(n for m, n in Simulator(job, {}).run().loads.items() if m in free)
    real = sum(n for m, n in job.loads.items() if m in free)
    return abs(simulated - real) <= max(FAITHFUL_N, FAITHFUL * real), simulated, real


def search(job: Job, fixed: set[str] = frozenset()) -> dict[str, float]:
    """The changes to ``job.knobs`` that cost least, one knob at a time until
    none helps; those that add next to nothing are left out."""
    best, known = {}, {}

    def price(change: dict) -> float:
        key = tuple(sorted(change.items()))
        if key not in known:
            known[key] = cost(job, change)
        return known[key]

    base = price({})
    for _ in range(4):
        before = price(best)
        for knob, values in KNOBS.items():
            if knob in fixed:
                continue
            trials = [{**best, knob: v} for v in values if v != job.knobs[knob]]
            trials.append({k: v for k, v in best.items() if k != knob})
            best = min([best, *trials], key=price)
        if price(best) >= before:
            break
    for knob in list(best):
        without = {k: v for k, v in best.items() if k != knob}
        if price(without) - price(best) <= 0.1 * max(0.0, base - price(best)):
            best = without
    return best


def advise(job: Job, fixed: set[str] = frozenset()) -> dict:
    """What to change, why, and what it should give (seconds a day)."""
    out = {"requests": len(job.requests), "days": round(job.days, 1), "change": {}, "why_not": ""}
    if len(job.requests) < MIN_REQUESTS or job.days < MIN_DAYS:
        out["why_not"] = (f"too little to go on: {len(job.requests)} requests over {job.days:.1f} days "
                          f"(needs {MIN_REQUESTS} over {MIN_DAYS:.0f})")
        return out
    ok, simulated, real = faithful(job)
    out.update(simulated_loads=simulated, real_loads=real)
    now = Simulator(job, {}).run()
    out["lost"] = {k: round(v / job.days, 1) for k, v in now.parts.items() if not k.startswith("w_")}
    if not ok:
        out["why_not"] = f"the simulation is off: {simulated} loads where the server made {real}"
        return out
    start, end = job.requests[0].start, job.requests[-1].start
    split = end - JUDGED_SHARE * (end - start)
    older, latest = job.part(start, split), job.part(split, end + 1)
    change = search(older, fixed)
    if not change:
        out["why_not"] = "the settings in use are the best it found"
        return out
    days = max(latest.days, 1e-6)
    before, after = cost(latest, {}), cost(latest, change)
    gain = (before - after) / days
    out.update(tried=change, gain_s=round(gain, 1), cost_s=round(before / days, 1))
    if gain < MIN_GAIN_S or gain < MIN_GAIN * before / days:
        out["why_not"] = (f"the best change found on the older days saves {gain:.0f} s a day on the latest: "
                          "not worth it")
        return out
    days = by_day(job, change)
    usual = (sum(days) - max(days)) / max(1, len(days) - 1)
    out["usual_gain_s"] = round(usual, 1)
    if usual < MIN_GAIN_S / 2:
        out["why_not"] = (f"the best change found saves {gain:.0f} s a day, but nearly all on one day "
                          f"({usual:.0f} s a day without it)")
        return out
    out["change"] = change
    return out


def by_day(job: Job, change: dict[str, float]) -> list[float]:
    """Seconds ``change`` saves on each day, taken on its own."""
    out, start = [], job.requests[0].start
    for day in range(max(1, round(job.days))):
        part = job.part(start + day * 86400, start + (day + 1) * 86400)
        if part.requests:
            out.append(cost(part, {}) - cost(part, change))
    return out


def judge(job: Job, before: dict[str, float], since: float) -> dict | None:
    """Did the change made at ``since`` help? The requests after it, with the
    settings in use and with the ones ``before``. None: too early to say."""
    after = job.part(since, math.inf)
    age = (job.requests[-1].start - since) / 86400 if job.requests else 0.0
    if age < JUDGE_DAYS or len(after.requests) < JUDGE_REQUESTS:
        return None
    gain = (cost(after, before) - cost(after, {})) / age
    return {"outcome": "kept" if gain > 0 else "undone", "measured": round(gain, 1)}


# ── from the request log ─────────────────────────────────────────────────────

FORCED = ("shutdown", "admin", "reload", "engine exited", "larger context")
OURS = "sallama-trial"  # client of watch.py's trials: not what the machine is for


def build(raw: dict) -> Job:
    """A ``Job`` from what the manager writes for it (JSON)."""
    facts = {}
    for name, f in raw["models"].items():
        facts[name] = Facts(
            options=[{int(d): b for d, b in o.items()} for o in f["options"]],
            layouts=[(n, {int(d): b for d, b in o.items()}) for n, o in f.get("layouts") or []],
            layers=f.get("layers") or 0, contexts=[tuple(c) for c in f.get("contexts") or []],
            ctx=f.get("ctx") or 0, size=f.get("size") or 0, pinned=bool(f.get("pinned")),
            keep_alive=f.get("keep_alive"))
    requests, read, speed = [], defaultdict(lambda: [0, 0.0]), defaultdict(list)
    for r in raw["requests"]:
        name = r["model"]
        if name not in facts or r.get("client") == OURS:
            continue
        cached, prompt_s, gen_s = max(0, r["cached"] or 0), (r["prompt_ms"] or 0) / 1000, (r["gen_ms"] or 0) / 1000
        tokens = max(0, (r["prompt"] or 0) - cached)
        if tokens >= 64 and prompt_s > 0:
            read[name][0] += tokens
            read[name][1] += prompt_s
        if gen_s > 0 and (r["gen"] or 0) >= 20:
            speed[(name, r["moe"] or 0)].append(r["gen"] / gen_s)
        again = (r["again"] or 0) if r["cause"] == "reload" else 0
        total = max(r["seconds"] or 0.0, 0.0)
        busy = min(total, prompt_s + gen_s) or max(0.0, total - (r["wait"] or 0.0))
        requests.append((r, cached, again, tokens, prompt_s, gen_s, busy, total))
    for name, (tokens, seconds) in read.items():
        facts[name].read_s = seconds / tokens
    for name, f in facts.items():
        full = speed.get((name, 0)) or []
        partly = [(moe, v) for (n, moe), vs in speed.items() if n == name and moe for v in vs]
        if f.layers and len(full) >= MIN_SPEED and len(partly) >= MIN_SPEED:
            top, share = _median(full), sum(m for m, _ in partly) / len(partly) / f.layers
            f.slow = max(0.0, (top / _median([v for _, v in partly]) - 1) / share)
    out = []
    for r, cached, again, tokens, prompt_s, gen_s, busy, total in requests:
        out.append(Request(
            start=r["at"] - total, model=r["model"], prio=r["prio"] or "interactive", session=r["session"] or "",
            engine_s=max(0.0, busy - again * facts[r["model"]].read_s), write_s=gen_s, prompt=r["prompt"] or 0,
            warm=cached + again, written=r["gen"] or 0, moe=r["moe"] or 0))
    who = [r["session"] or f"{r['client']} {r['model']}" for r, *_ in requests]
    order = sorted(range(len(out)), key=lambda i: out[i].start)
    out = [out[i] for i in order]
    chain(out, [who[i] for i in order])
    seconds, loads = defaultdict(list), Counter()
    first = out[0].start if out else 0.0
    for at, name, took in raw["loads"]:
        if name in facts:
            seconds[name].append(took or 0.0)
            loads[name] += at >= first - 60
    for name, values in seconds.items():
        facts[name].load_s = _median(values)
    cuts = sorted((at, name) for at, name, why in raw["unloads"]
                  if name in facts and str(why or "").startswith(FORCED))
    return Job(out, cuts, facts, {int(d): b for d, b in raw["totals"].items()}, dict(loads),
               {k: float(v) for k, v in raw["knobs"].items()})


def _median(values: list[float]) -> float:
    v = sorted(values)
    return v[len(v) // 2]


def work(raw: dict) -> dict:
    """One night's run: judge the last change if there is one, else look for another."""
    job = build(raw)
    trial = raw.get("trial")
    if trial:
        verdict = judge(job, trial["before"], trial["at"])
        age = (raw["now"] - trial["at"]) / 86400
        if verdict is None and age >= GIVE_UP_DAYS:
            verdict = {"outcome": "undone", "measured": None}
        return {"requests": len(job.requests), "days": round(job.days, 1), "change": {}, "verdict": verdict,
                "why_not": "" if verdict else "the last change is still on trial"}
    return advise(job, set(raw.get("fixed") or []))


def main() -> int:
    os.nice(19)
    json.dump(work(json.load(sys.stdin)), sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
