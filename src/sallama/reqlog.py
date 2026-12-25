"""Request log (M8 phase 1, PLAN.md §8): what sallama learns from.

``stats.py`` keeps 15 minutes in memory and ``/metrics`` keeps totals; this
keeps cases: one row per request, load, unload, parked cache and speech
measurement, in ``home/requests.db`` (SQLite) for ``request_log_days``.

No text is kept. A prompt is stored as a chain of salted hashes, one per
``BLOCK`` characters, each covering everything before it. Two prompts share
as much text at the start as they share hashes, which tells apart, for every
prompt the engine had to read:

- new text, which no cache could have held;
- text read before (``again`` tokens), and why its cache was not used:
  ``reload``: the model was loaded again since;
  ``slot_taken``: another conversation had the slot since;
  ``other_conversation``: only another conversation had read it;
  ``engine``: it was still in its slot, and the engine did not use it.

Rows are written by a thread of its own, in batches: a request never waits
for the disk. Nothing is written before ``open()`` (the server calls it; tools
that only build a ``ModelManager`` do not).
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

BLOCK = 1024  # characters a hash covers: about 300 tokens
MAX_BLOCKS = 4096  # hashed per prompt: 4 MB of text
HASH = 8  # bytes
INDEX = 200_000  # hashes remembered to recognise text read before
INDEX_AGE = 24 * 3600
AGAIN_MIN = 256  # fewer tokens read again than this is noise (a block is ~300)
CAUSES = ("reload", "slot_taken", "other_conversation", "engine")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB);
CREATE TABLE IF NOT EXISTS requests (
  at REAL, model TEXT, served_by TEXT, client TEXT, class TEXT, ok INTEGER,
  session BLOB, seconds REAL, wait_s REAL, prompt_ms REAL, gen_ms REAL,
  prompt_tokens INTEGER, cached_tokens INTEGER, gen_tokens INTEGER, restored INTEGER,
  slot INTEGER, slots_busy INTEGER, slots INTEGER, queued INTEGER, ctx INTEGER, cpu_moe INTEGER,
  device TEXT, loaded_at REAL, vision INTEGER, tools INTEGER,
  again INTEGER, cause TEXT, blocks BLOB, busy_avg REAL, slot_wait_s REAL);
CREATE INDEX IF NOT EXISTS requests_at ON requests (at);
CREATE TABLE IF NOT EXISTS loads (at REAL, model TEXT, ok INTEGER, seconds REAL);
CREATE INDEX IF NOT EXISTS loads_at ON loads (at);
CREATE TABLE IF NOT EXISTS unloads (at REAL, model TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS unloads_at ON unloads (at);
CREATE TABLE IF NOT EXISTS parks (
  at REAL, model TEXT, cache BLOB, at_unload INTEGER, tokens INTEGER, bytes INTEGER, seconds REAL,
  outcome TEXT, outcome_at REAL, client TEXT, restore_s REAL);
CREATE INDEX IF NOT EXISTS parks_at ON parks (at);
CREATE INDEX IF NOT EXISTS parks_cache ON parks (model, cache);
CREATE TABLE IF NOT EXISTS changes (
  at REAL, model TEXT, slots INTEGER, before INTEGER, ctx INTEGER, reason TEXT, speed REAL, expected REAL,
  measured REAL, outcome TEXT, outcome_at REAL);
CREATE INDEX IF NOT EXISTS changes_at ON changes (at);
CREATE TABLE IF NOT EXISTS knobs (
  at REAL, knob TEXT, before REAL, after REAL, expected REAL, measured REAL, outcome TEXT, outcome_at REAL);
CREATE INDEX IF NOT EXISTS knobs_at ON knobs (at);
CREATE TABLE IF NOT EXISTS speech_work (at REAL, model TEXT, device TEXT, audio_s REAL, bytes INTEGER, oom INTEGER);
CREATE INDEX IF NOT EXISTS speech_work_at ON speech_work (at);
"""
# Columns added since the first version, for a file made by it.
ADDED = {"requests": {"busy_avg": "REAL", "slot_wait_s": "REAL"},
         "parks": {"client": "TEXT", "restore_s": "REAL"}}
TABLES = ("requests", "loads", "unloads", "parks", "speech_work", "changes", "knobs")


@dataclass
class Seen:
    """Who last read the text up to one block."""

    at: float
    session: bytes
    loaded_at: float


@dataclass
class Served:
    """Where a request ran, noted when it got its slot (``RequestInfo.served``)."""

    key: str
    loaded_at: float = 0.0
    slots_busy: int = 0  # this request included
    slots: int = 1
    queued: int = 0  # still waiting for this model
    ctx: int = 0
    cpu_moe: int = 0
    device: str = ""
    slot_wait_s: float = 0.0  # of its wait, the part for a slot (the rest: a load)
    clock: object = None  # learn.BusyClock of the engine
    busy_avg: float = 0.0  # requests running at once while it was written


@dataclass
class RequestLog:
    path: Path
    keep_days: int = 90
    dropped: int = 0  # rows not written (disk errors)
    _salt: bytes = b""
    _queue: queue.SimpleQueue | None = None
    _thread: threading.Thread | None = None
    _seen: OrderedDict = field(default_factory=OrderedDict)  # (model, hash) -> Seen
    _in_slot: dict = field(default_factory=dict)  # (model, slot) -> (loaded_at, session)
    _pruned: float = 0.0

    # ── life ─────────────────────────────────────────────────────────────
    @property
    def on(self) -> bool:
        return self._queue is not None and self.keep_days > 0

    def open(self) -> None:
        """Start writing. A log that cannot be opened is off, with a warning."""
        if self._queue is not None or self.keep_days <= 0:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
            with closing(self._connect()) as db, db:
                db.executescript(SCHEMA)
                for table, columns in ADDED.items():
                    have = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
                    for name, kind in columns.items():
                        if name not in have:
                            db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
                db.execute("INSERT OR IGNORE INTO meta VALUES ('salt', ?)", (os.urandom(16),))
                self._salt = db.execute("SELECT value FROM meta WHERE key = 'salt'").fetchone()[0]
                self._remember(db)
        except (sqlite3.Error, OSError) as exc:
            log.warning("request log is off: cannot open %s: %s", self.path, exc)
            return
        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._write_loop, name="request-log", daemon=True)
        self._thread.start()
        self.prune()

    def close(self) -> None:
        """Write what is queued and stop."""
        if self._queue is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=10)
        self._queue = self._thread = None

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA synchronous = NORMAL")
        return db

    def _remember(self, db) -> None:
        """The last day's prompts, so a restart shows as the reload it is."""
        rows = db.execute("SELECT at, served_by, session, loaded_at, blocks FROM requests "
                          "WHERE at >= ? AND blocks IS NOT NULL ORDER BY at", (time.time() - INDEX_AGE,))
        for at, key, session, loaded_at, blocks in rows:
            self._learn(key, _split(blocks), Seen(at, session or b"", loaded_at or 0.0))

    def prune(self, now: float | None = None) -> None:
        """Forget rows older than ``keep_days`` (at most once a day)."""
        now = now or time.time()
        if not self.on or now - self._pruned < 86400:
            return
        self._pruned = now
        for table in TABLES:
            self._put(f"DELETE FROM {table} WHERE at < ?", (now - self.keep_days * 86400,))

    # ── writing ──────────────────────────────────────────────────────────
    def _put(self, sql: str, args: tuple) -> None:
        q = self._queue
        if q is not None and self.keep_days > 0:
            q.put((sql, args))

    def _insert(self, table: str, **row) -> None:
        self._put(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                  tuple(row.values()))

    def _write_loop(self) -> None:
        q, db, last = self._queue, None, False
        while not last:
            batch = [q.get()]
            while not q.empty():
                batch.append(q.get())
            last = batch[-1] is None
            batch = [b for b in batch if b is not None]
            if not batch:
                continue
            try:
                db = db or self._connect()
                with db:
                    for sql, args in batch:
                        db.execute(sql, args)
            except sqlite3.Error as exc:
                if not self.dropped:
                    log.warning("cannot write the request log: %s", exc)
                self.dropped += len(batch)
        if db is not None:
            db.close()

    # ── hashes ───────────────────────────────────────────────────────────
    def digest(self, text: str) -> bytes:
        return hashlib.blake2b(text.encode(errors="replace"), key=self._salt, digest_size=HASH).digest()

    def blocks(self, text: str) -> list[bytes]:
        """One hash per whole block, each chained to the ones before."""
        out, prev = [], b""
        for i in range(0, min(len(text) - BLOCK + 1, MAX_BLOCKS * BLOCK), BLOCK):
            prev = hashlib.blake2b(prev + text[i:i + BLOCK].encode(errors="replace"), key=self._salt,
                                   digest_size=HASH).digest()
            out.append(prev)
        return out

    def _learn(self, key: str, blocks: list[bytes], seen: Seen) -> None:
        for h in blocks:
            self._seen[(key, h)] = seen
            self._seen.move_to_end((key, h))
        while len(self._seen) > INDEX:
            self._seen.popitem(last=False)

    def _read_before(self, key: str, blocks: list[bytes], now: float) -> tuple[int, Seen | None]:
        """How many leading blocks this model read in the last day, and when last."""
        n, last = 0, None
        for h in blocks:
            seen = self._seen.get((key, h))
            if seen is None or now - seen.at > INDEX_AGE:
                break
            n, last = n + 1, seen
        return n, last

    def _cause(self, key: str, slot: int, session: bytes, loaded_at: float, seen: Seen) -> str:
        if seen.loaded_at != loaded_at:
            return "reload"
        if seen.session != session:
            return "other_conversation"
        return "engine" if self._in_slot.get((key, slot)) == (loaded_at, session) else "slot_taken"

    # ── events ───────────────────────────────────────────────────────────
    def event(self, e, info=None) -> None:
        """A ``stats.Event``; ``info``: the ``RequestInfo`` being served."""
        if not self.on:
            return
        if e.kind == "load":
            self._insert("loads", at=e.at, model=e.model, ok=int(e.ok), seconds=e.seconds)
        elif e.kind == "unload":
            self._insert("unloads", at=e.at, model=e.model, reason=e.error)
        elif e.kind == "request":
            self._request(e, info)

    def _request(self, e, info) -> None:
        served = getattr(info, "served", None) or Served(e.model)
        needs = getattr(info, "needs", None) or {}
        session = self.digest(info.session) if info is not None and info.session else b""
        text = needs.get("log_text") or ""
        blocks, again, cause = [], 0, ""
        if text and e.ok:
            blocks = self.blocks(text)
            n, seen = self._read_before(served.key, blocks, e.at)
            if seen is not None and e.cached_tokens >= 0:
                known = e.prompt_tokens * n * BLOCK // len(text)
                again = max(0, known - e.cached_tokens)
                if again >= AGAIN_MIN:
                    cause = self._cause(served.key, e.slot, session, served.loaded_at, seen)
                else:
                    again = 0
            self._learn(served.key, blocks, Seen(e.at, session, served.loaded_at))
        if e.slot >= 0:
            self._in_slot[(served.key, e.slot)] = (served.loaded_at, session)
        self._insert(
            "requests", at=e.at, model=e.model, served_by=served.key, client=e.client, ok=int(e.ok),
            session=session or None, seconds=round(e.seconds, 3), wait_s=e.wait_s, prompt_ms=e.prompt_ms,
            gen_ms=e.gen_ms, prompt_tokens=e.prompt_tokens, cached_tokens=e.cached_tokens, gen_tokens=e.gen_tokens,
            restored=e.restored, slot=e.slot, slots_busy=served.slots_busy, slots=served.slots,
            queued=served.queued, ctx=served.ctx, cpu_moe=served.cpu_moe, device=served.device,
            loaded_at=served.loaded_at, vision=int(bool(needs.get("vision"))), tools=int(bool(needs.get("tools"))),
            again=again, cause=cause, blocks=b"".join(blocks) or None, busy_avg=round(served.busy_avg, 2),
            slot_wait_s=round(served.slot_wait_s, 3), **{"class": e.priority})

    def parked(self, model: str, cache: str, *, tokens: int, nbytes: int, seconds: float, at_unload: bool,
               client: str = "") -> None:
        if self.on:
            self._insert("parks", at=time.time(), model=model, cache=self.digest(cache), at_unload=int(at_unload),
                         tokens=tokens, bytes=nbytes, seconds=round(seconds, 3), outcome="", client=client)

    def park_ended(self, model: str, cache: str, outcome: str, seconds: float = 0.0) -> None:
        """``restored`` (in ``seconds``), ``replaced`` (parked again), ``expired``, ``discarded`` or ``failed``."""
        if self.on:
            self._put("UPDATE parks SET outcome = ?, outcome_at = ?, restore_s = ? "
                      "WHERE model = ? AND cache = ? AND outcome = ''",
                      (outcome, time.time(), round(seconds, 3), model, self.digest(cache)))

    def park_skipped(self, model: str, cache: str, *, tokens: int, client: str = "") -> None:
        """Not worth parking, says the learned rule (learn.py): ``skipped``,
        or ``missed`` once its conversation comes back."""
        if self.on:
            self._insert("parks", at=time.time(), model=model, cache=self.digest(cache), at_unload=0,
                         tokens=tokens, bytes=0, seconds=0.0, outcome="skipped", client=client)

    def park_missed(self, model: str, cache: str, within: float) -> None:
        if self.on:
            now = time.time()
            self._put("UPDATE parks SET outcome = 'missed', outcome_at = ? "
                      "WHERE model = ? AND cache = ? AND outcome = 'skipped' AND at >= ?",
                      (now, model, self.digest(cache), now - within))

    def changed(self, model: str, before: int, advice) -> None:
        """The number of slots, by ``learn.SlotRule``: what for, and what it should give."""
        if self.on:
            self._insert("changes", at=time.time(), model=model, slots=advice.slots, before=before, ctx=advice.ctx,
                         reason=advice.reason, speed=round(advice.speed, 1), expected=round(advice.expected, 1),
                         outcome="")

    def change_judged(self, model: str, slots: int, outcome: str, measured: float | None) -> None:
        """``kept`` or ``undone`` (it wrote no faster in all, or did not load)."""
        if self.on:
            self._put("UPDATE changes SET outcome = ?, outcome_at = ?, measured = ? "
                      "WHERE model = ? AND slots = ? AND outcome != 'undone'",
                      (outcome, time.time(), measured and round(measured, 1), model, slots))

    def changes(self, since: float = 0.0) -> list[dict]:
        """Oldest first."""
        return self._read("SELECT * FROM changes WHERE at >= ? ORDER BY at", since)

    def _read(self, sql: str, *args) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)) as db:
                db.row_factory = sqlite3.Row
                return [dict(r) for r in db.execute(sql, args)]
        except sqlite3.Error as exc:
            log.warning("cannot read the request log: %s", exc)
            return []

    def knob_changed(self, at: float, knob: str, before: float, after: float, expected: float) -> None:
        """A scheduler setting, by the nightly tuner. One night's changes share ``at``."""
        if self.on:
            self._insert("knobs", at=at, knob=knob, before=before, after=after, expected=expected, outcome="")

    def knobs_judged(self, at: float, outcome: str, measured: float | None) -> None:
        """``kept``, ``undone`` or ``by hand`` (somebody set one of them since)."""
        if self.on:
            self._put("UPDATE knobs SET outcome = ?, outcome_at = ?, measured = ? WHERE at = ?",
                      (outcome, time.time(), measured, at))

    def knob_changes(self, since: float = 0.0) -> list[dict]:
        return self._read("SELECT * FROM knobs WHERE at >= ? ORDER BY at, knob", since)

    def trace(self, since: float) -> dict:
        """What ``tuner.build`` replays."""
        requests = self._read(
            "SELECT at, served_by AS model, client, class AS prio, session, seconds, wait_s AS wait, prompt_ms, gen_ms, "
            "prompt_tokens AS prompt, cached_tokens AS cached, gen_tokens AS gen, again, cause, cpu_moe AS moe "
            "FROM requests WHERE at >= ? AND ok ORDER BY at", since)
        for r in requests:
            r["session"] = r["session"].hex() if r["session"] else ""
        loads = self._read("SELECT at, model, seconds FROM loads WHERE at >= ? AND ok ORDER BY at", since)
        unloads = self._read("SELECT at, model, reason FROM unloads WHERE at >= ? ORDER BY at", since)
        return {"requests": requests, "loads": [list(r.values()) for r in loads],
                "unloads": [list(r.values()) for r in unloads]}

    def usage(self, since: float, but: str = "") -> list[dict]:
        """What each model is asked to do (watch.py), the busiest first."""
        return self._read(
            "SELECT model, count(*) AS requests, sum(prompt_ms + gen_ms) / 1000.0 AS busy_s, avg(tools) AS tools, "
            "avg(vision) AS vision, max(prompt_tokens + gen_tokens) AS longest, "
            "1000.0 * sum(CASE WHEN gen_ms > 0 THEN gen_tokens ELSE 0 END) / nullif(sum(gen_ms), 0) AS tok_s "
            "FROM requests WHERE at >= ? AND ok AND client IS NOT ? GROUP BY model ORDER BY busy_s DESC, requests DESC",
            since, but)

    def speech(self, model: str, device: str, audio_s: float, nbytes: int, oom: bool) -> None:
        if self.on:
            self._insert("speech_work", at=time.time(), model=model, device=device, audio_s=round(audio_s, 2),
                         bytes=int(nbytes), oom=int(oom))

    # ── reading ──────────────────────────────────────────────────────────
    def history(self, since: float, limit: int = 5000) -> tuple[list, list]:
        """What ``learn.Learned.replay`` takes: the latest requests and caches
        that left a slot for another conversation, oldest first."""
        if not self.on:
            return [], []
        try:
            with closing(self._connect()) as db:
                requests = db.execute(
                    "SELECT served_by, device, cpu_moe, prompt_tokens, cached_tokens, prompt_ms, gen_tokens, gen_ms, "
                    "restored, coalesce(busy_avg, 0), coalesce(slot_wait_s, 0), at FROM requests WHERE at >= ? AND ok AND (prompt_ms > 0 OR gen_ms > 0) "
                    "ORDER BY at DESC LIMIT ?", (since, limit)).fetchall()
                parks = db.execute(
                    "SELECT at, model, client, tokens, seconds, restore_s, outcome FROM parks "
                    "WHERE at >= ? AND NOT at_unload ORDER BY at DESC LIMIT ?", (since, limit)).fetchall()
        except sqlite3.Error as exc:
            log.warning("cannot read the request log: %s", exc)
            return [], []
        return [((r[0], r[1], r[2]), *r[3:]) for r in reversed(requests)], parks[::-1]

    def summary(self, since: float, model: str | None = None) -> dict:
        """Per model since ``since``: requests, waits, tokens read and read
        again by cause, speed by busy slots, loads, and what parking gave."""
        if not self.path.exists():
            return {"on": self.on, "models": [], "dropped": self.dropped}
        out: dict[str, dict] = {}

        def entry(name: str) -> dict:
            return out.setdefault(name, {
                "model": name, "requests": 0, "failed": 0, "waited": 0, "wait_s": 0.0, "prompt_tokens": 0,
                "cached_tokens": 0, "read_tokens": 0, "prompt_s": 0.0, "gen_tokens": 0, "gen_s": 0.0,
                "again": {}, "speed": {}, "loads": 0, "load_s": 0.0, "parks": {}, "park_s": 0.0})

        where, args = "at >= ?", [since]
        if model:
            where += " AND (model = ? OR model LIKE ? ESCAPE '\\')"
            like = model.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            args += [model, like + "@%"]
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)) as db:
            for r in db.execute(
                    "SELECT model, count(*), sum(1 - ok), sum(wait_s > 0.5), sum(wait_s), sum(prompt_tokens), "
                    "sum(max(cached_tokens, 0)), "
                    "sum(CASE WHEN cached_tokens >= 0 THEN prompt_tokens - cached_tokens ELSE 0 END), "
                    "sum(prompt_ms), sum(gen_tokens), sum(gen_ms) "
                    f"FROM requests WHERE {where} GROUP BY model", args):
                entry(r[0]).update(
                    requests=r[1], failed=r[2], waited=r[3], wait_s=round(r[4] or 0, 1), prompt_tokens=r[5],
                    cached_tokens=r[6], read_tokens=r[7], prompt_s=round((r[8] or 0) / 1000, 1), gen_tokens=r[9],
                    gen_s=round((r[10] or 0) / 1000, 1))
            for name, cause, n, tokens in db.execute(
                    f"SELECT model, cause, count(*), sum(again) FROM requests WHERE {where} AND cause != '' "
                    "GROUP BY model, cause", args):
                entry(name)["again"][cause] = {"requests": n, "tokens": tokens}
            for name, busy, tokens, ms in db.execute(
                    "SELECT model, CAST(round(coalesce(nullif(busy_avg, 0), slots_busy)) AS INTEGER) AS busy, "
                    f"sum(gen_tokens), sum(gen_ms) FROM requests WHERE {where} AND gen_ms > 0 AND slots_busy > 0 "
                    "GROUP BY model, busy", args):
                entry(name)["speed"][busy] = round(1000 * tokens / ms, 1)
            for name, n, s in db.execute(
                    f"SELECT model, count(*), sum(seconds) FROM loads WHERE {where} AND ok GROUP BY model", args):
                entry(name).update(loads=n, load_s=round(s or 0, 1))
            for name, outcome, n, s in db.execute(
                    f"SELECT model, outcome, count(*), sum(seconds) FROM parks WHERE {where} "
                    "GROUP BY model, outcome", args):
                entry(name)["parks"][outcome or "waiting"] = n
                entry(name)["park_s"] = round(entry(name)["park_s"] + (s or 0), 1)
        models = sorted(out.values(), key=lambda m: -(m["prompt_s"] + m["gen_s"]))
        return {"on": self.on, "models": models, "dropped": self.dropped, "bytes": self.path.stat().st_size}


def _split(blob: bytes) -> list[bytes]:
    return [blob[i:i + HASH] for i in range(0, len(blob), HASH)]
