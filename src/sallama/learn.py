"""Estimators that learn from the request log (M8 phase 2, PLAN.md §8).

Plain counts and straight lines, no LLM and no numpy: each is a few numbers
that fade, so an old habit is forgotten. Each says nothing (None) below a
minimum of cases, and the caller keeps its fixed rule.

- ``Speeds``: seconds to read and to write tokens, per model and layout
  (device, experts in RAM). A measurement, like measured memory: it replaces
  the guess in eviction scores whatever ``self_tune`` says, except ``off``.
- ``ParkRule``: is a cache worth saving when another conversation takes its
  slot? Today every cache of ``park_min_tokens`` is; in the logs of 2026-12-12
  to 24, 1 in 6 came back. The rule parks when

      chance to come back x (time to read it again - time to restore) > time to save

  A change of behaviour, so it follows ``self_tune``: ``suggest`` decides and
  keeps the score but parks as before, ``apply`` obeys it.

- ``SlotRule``: how many requests should a chat model write at once? One more
  when requests wait for a slot and writing with all of them busy is faster in
  all than with one less; one less when it turns out not to be. Also under
  ``self_tune``.

Whether a conversation came back is known for every cache, parked or not. So
the rule is always scored against today's, also while it is not obeyed, and
is not obeyed while it is behind.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

FADE = 0.95  # weight of a case, for every later one of its kind (about the last 20 count)
SPEED_FADE = 0.98  # speeds change less: about the last 50
MIN_CASES = 10  # caches seen, before their return rate is used
MIN_LINE = 5  # measurements, before a line is used
PRIOR = (1.0, 3.0)  # returned, not: what a new kind of cache is taken for
MIN_READ = 64  # tokens: shorter reads say more about overhead than speed
SAVE_S, RESTORE_S = 0.2, 0.15  # until measured
EXPLORE = 20  # one in so many caches not worth it is parked all the same: it keeps the timings fresh
BEHIND_S = 5.0  # seconds lost against today's rule before it is no longer obeyed
LEARN_DAYS = 14  # of the request log, read at start
WAIT_WINDOW = 86400.0  # requests that waited for a slot this recently count
MIN_WAITS, MIN_WAIT_S = 3, 10.0  # so many, and so long in all, ask for one more
WAITED = 0.5  # seconds: less is no wait
MIN_BUSY = 5  # requests written with so many slots busy, before that speed is used
WORTH = 1.1  # times faster in all, for a slot to be worth having
REFUSED = 7 * 86400.0  # a number of slots that did not help is not tried again for so long


@dataclass
class Line:
    """y = fixed + slope * x, least squares over measurements that fade."""

    fade: float = SPEED_FADE
    n: int = 0
    w: float = 0.0
    x: float = 0.0
    y: float = 0.0
    xx: float = 0.0
    xy: float = 0.0

    def add(self, x: float, y: float) -> None:
        if not (x > 0 and y > 0):
            return
        self.n += 1
        for name, value in (("w", 1.0), ("x", x), ("y", y), ("xx", x * x), ("xy", x * y)):
            setattr(self, name, getattr(self, name) * self.fade + value)

    def at(self, x: float) -> float | None:
        if self.n < MIN_LINE:
            return None
        spread = self.w * self.xx - self.x ** 2
        if spread <= 1e-6 * self.w * self.xx:  # one size only: in proportion
            return self.y / self.x * x
        slope = (self.w * self.xy - self.x * self.y) / spread
        fixed = (self.y - slope * self.x) / self.w
        if slope < 0:
            return self.y / self.w
        return slope * x + fixed if fixed >= 0 else self.xy / self.xx * x


@dataclass
class Speeds:
    """Seconds to read and write, by (instance, device, experts in RAM)."""

    read: dict = field(default_factory=lambda: defaultdict(Line))
    write: dict = field(default_factory=lambda: defaultdict(Line))

    def add(self, layout: tuple, read_tokens: int, read_s: float, written: int, write_s: float) -> None:
        if read_tokens >= MIN_READ:
            self.read[layout].add(read_tokens, read_s)
        if written >= MIN_READ:
            self.write[layout].add(written, write_s)

    def read_seconds(self, layout: tuple, tokens: float) -> float | None:
        line = self.read.get(layout)
        return line.at(tokens) if line is not None and tokens > 0 else None


@dataclass
class Returns:
    back: float = 0.0
    gone: float = 0.0
    n: int = 0

    def add(self, back: bool) -> None:
        self.back = self.back * FADE + back
        self.gone = self.gone * FADE + (not back)
        self.n += 1

    @property
    def rate(self) -> float:
        a, b = PRIOR
        return (self.back + a) / (self.back + self.gone + a + b)


@dataclass
class Case:
    """One cache that had to leave its slot, waiting to know if it is missed."""

    at: float
    model: str
    client: str
    tokens: int
    save_s: float  # what parking it costs
    worth_s: float  # what parking it saves if its conversation comes back
    advice: bool | None  # the learned rule: park it? None: too little to say


@dataclass
class ParkRule:
    keep_s: float = 1800.0  # how long a parked cache waits (scheduler.cooldown)
    returns: dict = field(default_factory=lambda: defaultdict(Returns))  # kind -> Returns
    save: dict = field(default_factory=lambda: defaultdict(Line))  # model -> seconds by tokens
    restore: dict = field(default_factory=lambda: defaultdict(Line))
    used: dict = field(default_factory=dict)  # model -> share of restored caches that was reused
    pending: dict = field(default_factory=dict)  # (model, session) -> Case, oldest first
    score: dict = field(default_factory=lambda: defaultdict(float))  # model -> recent seconds won on today's rule
    behind: set = field(default_factory=set)  # models where it is not obeyed for now
    cases: dict = field(default_factory=lambda: defaultdict(int))  # model -> decided, outcome known
    spared: dict = field(default_factory=lambda: defaultdict(int))  # model -> of those, not worth parking
    gained: dict = field(default_factory=lambda: defaultdict(float))  # model -> seconds, all told
    _not_worth: int = 0

    @staticmethod
    def kinds(model: str, client: str, tokens: int) -> list[tuple]:
        """From the closest to the widest: the first with enough cases speaks."""
        size = int(math.log2(max(1, tokens)))
        return [(model, client, size), (model, None, size), (model, None, None)]

    def rate(self, model: str, client: str, tokens: int) -> float | None:
        for kind in self.kinds(model, client, tokens):
            r = self.returns.get(kind)
            if r is not None and r.n >= MIN_CASES:
                return r.rate
        return None

    def leaving(self, model: str, session: str, client: str, tokens: int, read_s: float | None,
                now: float) -> Case:
        """A cache leaves its slot. ``read_s``: time to read it again, if known."""
        self.expire(now)
        save_s = self.save[model].at(tokens) or SAVE_S
        rate, worth, advice = self.rate(model, client, tokens), 0.0, None
        if read_s is not None:
            worth = max(0.0, read_s * self.used.get(model, 1.0) - (self.restore[model].at(tokens) or RESTORE_S))
            if rate is not None:
                advice = rate * worth > save_s
        case = Case(now, model, client, tokens, save_s, worth, advice)
        self.pending.pop((model, session), None)
        self.pending[(model, session)] = case
        return case

    def obey(self, case: Case) -> bool:
        """Park this one? (``self_tune: apply``)"""
        if case.advice is not False or case.model in self.behind:
            return True
        self._not_worth += 1
        return self._not_worth % EXPLORE == 0

    def returned(self, model: str, session: str, now: float) -> bool:
        """``session`` needs a slot again: True if its cache had left one."""
        self.expire(now)
        case = self.pending.pop((model, session), None)
        if case is not None:
            self._learn(case, True)
        return case is not None

    def expire(self, now: float) -> None:
        while self.pending:
            key, case = next(iter(self.pending.items()))
            if now - case.at <= self.keep_s:
                return
            del self.pending[key]
            self._learn(case, False)

    def count(self, model: str, client: str, tokens: int, back: bool) -> None:
        for kind in dict.fromkeys(self.kinds(model, client, tokens)):
            self.returns[kind].add(back)

    def _learn(self, case: Case, back: bool) -> None:
        self.count(case.model, case.client, case.tokens, back)
        if case.advice is None:
            return
        m = case.model
        won = 0.0 if case.advice else case.save_s - back * case.worth_s  # against parking it
        self.cases[m] += 1
        self.spared[m] += not case.advice
        self.gained[m] += won
        self.score[m] = self.score[m] * SPEED_FADE + won
        if self.score[m] < -BEHIND_S:
            self.behind.add(m)
        elif self.score[m] >= 0:
            self.behind.discard(m)

    def reused(self, model: str, share: float) -> None:
        """How much of a restored cache the request did reuse (0..1)."""
        old = self.used.get(model, 1.0)
        self.used[model] = old * FADE + min(1.0, max(0.0, share)) * (1 - FADE)

    def summary(self, model: str) -> dict | None:
        r = self.returns.get((model, None, None))
        if r is None:
            return None
        return {"seen": r.n, "return_rate": round(r.rate, 3), "reused": round(self.used.get(model, 1.0), 3),
                "decided": self.cases[model], "not_worth": self.spared[model],
                "gain_s": round(self.gained[model], 1), "behind": model in self.behind}


# ── slots ────────────────────────────────────────────────────────────────────
class BusyClock:
    """How many requests ran at once, on average, over the last seconds."""

    def __init__(self, now: float | None = None):
        self._steps: deque[tuple[float, int]] = deque([(time.monotonic() if now is None else now, 0)], maxlen=512)

    def change(self, by: int, now: float | None = None) -> None:
        self._steps.append((time.monotonic() if now is None else now, max(0, self._steps[-1][1] + by)))

    def average(self, seconds: float, now: float | None = None) -> float:
        end = time.monotonic() if now is None else now
        start, area = max(end - seconds, self._steps[0][0]), 0.0
        if end <= start:
            return float(self._steps[-1][1])
        until = end
        for at, n in reversed(self._steps):
            area += n * max(0.0, until - max(at, start))
            until = min(until, at)
            if at <= start:
                break
        return area / (end - start)


@dataclass
class Rate:
    """Tokens a second of one request, over requests that fade."""

    n: int = 0
    tokens: float = 0.0
    seconds: float = 0.0

    def add(self, tokens: float, seconds: float) -> None:
        self.n += 1
        self.tokens = self.tokens * SPEED_FADE + tokens
        self.seconds = self.seconds * SPEED_FADE + seconds


@dataclass
class Advice:
    slots: int
    ctx: int  # tokens they need together
    speed: float  # in all, now
    expected: float  # in all, at best
    reason: str


@dataclass
class SlotRule:
    speeds: dict = field(default_factory=lambda: defaultdict(Rate))  # (layout, slots busy) -> Rate
    waits: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=1000)))  # model -> (at, seconds)
    sizes: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=200)))  # model -> tokens
    refused: dict = field(default_factory=dict)  # (model, slots) -> when

    def add(self, layout: tuple, at: float, size: int, written: int, write_s: float, busy: float,
            waited: float) -> None:
        model = layout[0]
        if waited >= WAITED:
            self.waits[model].append((at, waited))
        if size > 0:
            self.sizes[model].append(size)
        k = round(busy)
        if k >= 1 and abs(busy - k) <= 0.25 and written >= MIN_READ and write_s > 0:
            self.speeds[(layout, k)].add(written, write_s)

    def total(self, layout: tuple, busy: int) -> float | None:
        """Tokens a second in all, with ``busy`` requests being written."""
        r = self.speeds.get((layout, busy))
        return busy * r.tokens / r.seconds if r is not None and r.n >= MIN_BUSY else None

    def size(self, model: str) -> int:
        """Tokens a long request ends with (9 in 10 are shorter)."""
        sizes = sorted(self.sizes.get(model) or [0])
        return sizes[len(sizes) * 9 // 10]

    def waited(self, model: str, now: float) -> tuple[int, float]:
        recent = [s for at, s in self.waits.get(model, ()) if now - at <= WAIT_WINDOW]
        return len(recent), sum(recent)

    def helps(self, layout: tuple, slots: int) -> bool | None:
        """Is the last of ``slots`` worth having? None: not known yet."""
        if slots <= 1:
            return True
        now, before = self.total(layout, slots), self.total(layout, slots - 1)
        return None if now is None or before is None else now >= WORTH * before

    def advise(self, layout: tuple, slots: int, *, base: int, most: int, now: float) -> Advice | None:
        """Another number of slots than ``slots``. Never fewer than ``base``
        (what the settings say), nor more than ``most``."""
        model, speed = layout[0], self.total(layout, slots)
        helps = self.helps(layout, slots)
        if slots > base and helps is False:
            before = self.total(layout, slots - 1)
            return Advice(slots - 1, 0, speed, before,
                          f"{speed:.0f} tok/s in all with {slots} busy, {before:.0f} with {slots - 1}")
        n, seconds = self.waited(model, now)
        if slots >= most or n < MIN_WAITS or seconds < MIN_WAIT_S or not helps or speed is None:
            return None
        if now - self.refused.get((model, slots + 1), -REFUSED) < REFUSED or self.helps(layout, slots + 1) is False:
            return None
        gain = speed - (self.total(layout, slots - 1) or 0.0) if slots > 1 else speed
        return Advice(slots + 1, self.size(model) * (slots + 1), speed, speed + gain,
                      f"{n} requests waited {seconds:.0f} s for a slot in a day; {speed:.0f} tok/s in all "
                      f"with {slots} busy")

    def answered(self, model: str) -> None:
        """The number of slots changed: earlier waits have had their answer."""
        self.waits.pop(model, None)


@dataclass
class Learned:
    speeds: Speeds = field(default_factory=Speeds)
    parks: ParkRule = field(default_factory=ParkRule)
    slots: SlotRule = field(default_factory=SlotRule)

    def request(self, layout: tuple, prompt: int, cached: int, prompt_ms: float, written: int, write_ms: float,
                restored: int, busy: float = 0.0, waited: float = 0.0, at: float = 0.0) -> None:
        self.speeds.add(layout, prompt - cached if cached >= 0 else 0, prompt_ms / 1000, written, write_ms / 1000)
        self.slots.add(layout, at, prompt + written, written, write_ms / 1000, busy, waited)
        if restored > 0 and cached >= 0:
            self.parks.reused(layout[0], cached / restored)

    def replay(self, requests, parks, now: float, changes=()) -> None:
        """From the request log, oldest first (``RequestLog.history``)."""
        for layout, *rest in requests:
            self.request(layout, *rest)
        for at, model, before, after, outcome in changes:
            if outcome == "undone":
                self.slots.refused[(model, after)] = at
            waits = [w for w in self.slots.waits.get(model, ()) if w[0] > at]
            self.slots.waits[model] = deque(waits, maxlen=1000)
        for at, model, client, tokens, seconds, restore_s, outcome in parks:
            if outcome in ("restored", "missed"):
                self.parks.count(model, client or "", tokens, True)
            elif outcome == "expired" or (outcome == "skipped" and now - at > self.parks.keep_s):
                self.parks.count(model, client or "", tokens, False)
            self.parks.save[model].add(tokens, seconds or 0.0)
            self.parks.restore[model].add(tokens, restore_s or 0.0)

    def summary(self) -> dict:
        """What is known, for ``/admin/history``."""
        out: dict[str, dict] = {}
        for layout, line in self.speeds.read.items():
            s = line.at(4096)
            if s:
                out.setdefault(layout[0], {}).setdefault("layouts", {}).setdefault(_name(layout), {})[
                    "read_tok_s"] = round(4096 / s)
        for layout, line in self.speeds.write.items():
            s = line.at(512)
            if s:
                out.setdefault(layout[0], {}).setdefault("layouts", {}).setdefault(_name(layout), {})[
                    "write_tok_s"] = round(512 / s, 1)
        for layout, busy in sorted(self.slots.speeds, key=lambda k: k[1]):
            total = self.slots.total(layout, busy)
            if total:
                out.setdefault(layout[0], {}).setdefault("layouts", {}).setdefault(_name(layout), {}).setdefault(
                    "write_in_all", {})[busy] = round(total, 1)
        for model in {k[0] for k in self.parks.returns}:
            out.setdefault(model, {})["parking"] = self.parks.summary(model)
        return out


def _name(layout: tuple) -> str:
    _, device, cpu_moe = layout
    return (device or "default") + (f", {cpu_moe} layers of experts in RAM" if cpu_moe else "")
