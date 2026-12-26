"""Cool-down and parked prompt caches (PLAN.md §5).

1. Parked prompt caches, one file per conversation. A chat slot's cache is
   saved (llama-server ``/slots/{id}?action=save``) into a folder on tmpfs
   named by model and settings fingerprint:
   - when its slot is given to another conversation (session affinity, M3),
     and restored into a slot when its conversation comes back;
   - when the model is unloaded: every slot that holds a cache, restored into
     the same slot when the model loads again with the same settings.
   Measured 2026-12-12 (gemma4:e2b, CPU, 3k-token prompt): after a restart
   3,037 of 3,056 tokens reused, against 0 without; save 7 ms, restore 5 ms,
   30 MB. Kept for the cool-down; beyond the RAM budget the oldest move to
   disk. The folders outlive the server process, so a restart keeps them too.

2. Weights in page cache. Unloading leaves the weights file in the Linux
   page cache by accident; nothing protects it. ``resident_fraction`` says how
   much is still cached (mincore) and ``warm`` reads it back in
   (posix_fadvise WILLNEED). No mlock: other programs come first.
"""

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .sessions import file_name

log = logging.getLogger(__name__)

META = "parked.json"


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


@dataclass
class ParkedSlot:
    file: str  # in the model's folder
    tokens: int
    bytes: int
    saved_at: float
    session: str = ""  # "" when the conversation is not known
    slot: int | None = None  # the slot it held at unload: restored there at load
    on_disk: bool = False


@dataclass
class Parked:
    """Parked caches of one model, all from engines with one fingerprint."""

    model: str
    fingerprint: str
    slots: list[ParkedSlot] = field(default_factory=list)

    @property
    def bytes(self) -> int:
        return sum(s.bytes for s in self.slots)

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.slots)

    @property
    def saved_at(self) -> float:
        return max((s.saved_at for s in self.slots), default=0.0)

    @property
    def on_disk(self) -> bool:
        return bool(self.slots) and all(s.on_disk for s in self.slots)


class Parking:
    """Parked prompt caches by model and conversation."""

    def __init__(self, ram_dir: Path, disk_dir: Path):
        self.ram_dir = ram_dir
        self.disk_dir = disk_dir
        self.entries: dict[str, Parked] = {}
        self.observer = None  # reqlog.RequestLog: told of each parked cache and how it ended
        self._scan()

    def slot_dir(self, model: str, fingerprint: str) -> Path:
        """The folder an engine with these settings saves into (made here)."""
        path = self.ram_dir / _safe(model) / fingerprint
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        return path

    def _ram(self, model: str, fingerprint: str) -> Path:
        return self.ram_dir / _safe(model) / fingerprint

    def _disk(self, model: str, fingerprint: str) -> Path:
        return self.disk_dir / _safe(model) / fingerprint

    def _where(self, entry: Parked, ps: ParkedSlot) -> Path:
        root = self._disk if ps.on_disk else self._ram
        return root(entry.model, entry.fingerprint) / ps.file

    # ── metadata on disk ─────────────────────────────────────────────────
    def _scan(self) -> None:
        """Pick up caches parked before a restart (also M2's one-entry format)."""
        found: dict[str, Parked] = {}
        for root in (self.disk_dir, self.ram_dir):
            for meta in root.glob(f"*/*/{META}"):
                try:
                    raw = json.loads(meta.read_text())
                    entry = Parked(raw["model"], raw["fingerprint"])
                    for s in raw["slots"]:
                        if "file" in s:
                            entry.slots.append(ParkedSlot(**s))
                        else:  # M2: {slot, tokens, bytes}, saved at unload
                            entry.slots.append(ParkedSlot(f"slot{s['slot']}.bin", int(s["tokens"]), int(s["bytes"]),
                                                          float(raw["saved_at"]), slot=int(s["slot"])))
                except (OSError, ValueError, KeyError, TypeError):
                    shutil.rmtree(meta.parent, ignore_errors=True)
                    continue
                old = found.get(entry.model)
                if old is not None and old.fingerprint == entry.fingerprint:
                    continue  # the same entry, met in the other root
                if old is None or old.saved_at < entry.saved_at:
                    found[entry.model] = entry
        for entry in found.values():
            kept = []
            for ps in entry.slots:  # where the file really is (tmpfs empties on reboot)
                if (self._ram(entry.model, entry.fingerprint) / ps.file).exists():
                    ps.on_disk = False
                elif (self._disk(entry.model, entry.fingerprint) / ps.file).exists():
                    ps.on_disk = True
                else:
                    continue
                kept.append(ps)
            entry.slots = kept
            if kept:
                self.entries[entry.model] = entry

    def _write_meta(self, entry: Parked) -> None:
        data = json.dumps({"model": entry.model, "fingerprint": entry.fingerprint,
                           "slots": [asdict(s) for s in entry.slots]})
        for folder, needed in ((self._ram(entry.model, entry.fingerprint), True),
                               (self._disk(entry.model, entry.fingerprint), any(s.on_disk for s in entry.slots))):
            meta = folder / META
            try:
                if not entry.slots:
                    meta.unlink(missing_ok=True)
                elif needed or meta.exists():
                    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                    meta.write_text(data)
            except OSError as exc:
                log.warning("writing %s failed: %s", meta, exc)

    # ── entries ──────────────────────────────────────────────────────────
    def _entry(self, model: str, fingerprint: str) -> Parked:
        """This model's entry for these settings; caches from others go."""
        entry = self.entries.get(model)
        if entry is not None and entry.fingerprint != fingerprint:
            log.info("%s: parked caches are from other settings; discarded", model)
            self.discard(model)
            entry = None
        if entry is None:
            entry = self.entries[model] = Parked(model, fingerprint)
        return entry

    def get(self, model: str, session: str) -> ParkedSlot | None:
        entry = self.entries.get(model)
        if entry is None or not session:
            return None
        name = file_name(session)
        return next((s for s in entry.slots if s.file == name), None)

    def sessions(self, model: str) -> list[str]:
        entry = self.entries.get(model)
        return [s.session for s in entry.slots if s.session] if entry else []

    def _drop(self, entry: Parked, ps: ParkedSlot, outcome: str, *, write: bool = True,
              seconds: float = 0.0) -> None:
        if self.observer is not None:
            self.observer.park_ended(entry.model, ps.file, outcome, seconds)
        for root in (self._ram, self._disk):
            (root(entry.model, entry.fingerprint) / ps.file).unlink(missing_ok=True)
        if ps in entry.slots:
            entry.slots.remove(ps)
        if write:
            self._write_meta(entry)
        if not entry.slots and self.entries.get(entry.model) is entry:
            del self.entries[entry.model]

    def discard(self, model: str) -> None:
        entry = self.entries.pop(model, None)
        if entry is None:
            return
        for ps in list(entry.slots):
            self._drop(entry, ps, "discarded", write=False)
        for root in (self._ram, self._disk):
            (root(model, entry.fingerprint) / META).unlink(missing_ok=True)

    # ── park and restore ─────────────────────────────────────────────────
    async def park_slot(self, model: str, fingerprint: str, engine, slot: int, session: str = "", *,
                        at_unload: bool = False, client: str = "") -> ParkedSlot | None:
        """Save one slot's cache as ``session``'s (replacing what it had parked)."""
        entry = self._entry(model, fingerprint)
        name = file_name(session) if session else f"slot{slot}.bin"
        old = next((s for s in entry.slots if s.file == name), None)
        if old is not None:
            self._drop(entry, old, "replaced", write=False)
            self.entries[model] = entry
        self.slot_dir(model, fingerprint)
        started = time.monotonic()
        try:
            r = await engine.save_slot(slot, name)
        except Exception as exc:
            log.warning("parking %s slot %d failed: %s", model, slot, exc)
            r = {}
        if not r.get("n_saved"):
            (self._ram(model, fingerprint) / name).unlink(missing_ok=True)
            self._write_meta(entry)
            if not entry.slots:
                self.entries.pop(model, None)
            return None
        ps = ParkedSlot(name, int(r["n_saved"]), int(r.get("n_written") or 0), time.time(), session,
                        slot if at_unload else None)
        entry.slots.append(ps)
        if self.observer is not None:
            self.observer.parked(model, name, tokens=ps.tokens, nbytes=ps.bytes,
                                 seconds=time.monotonic() - started, at_unload=at_unload, client=client)
        self.entries[model] = entry
        self._write_meta(entry)
        return ps

    async def park(self, model: str, fingerprint: str, engine, owners: dict[int, str] | None = None,
                   min_tokens: int = 1) -> Parked | None:
        """At unload: save every idle slot that holds a cache (as its owner's)."""
        try:
            slots = await engine.slots()
        except Exception as exc:  # engine gone or no /slots: nothing to save
            log.warning("parking %s: cannot list slots: %s", model, exc)
            return None
        owners = owners or {}
        count = 0
        for s in slots:
            tokens = int(s.get("n_prompt_tokens") or 0)
            if s.get("is_processing") or not tokens or tokens < min_tokens:
                continue
            if await self.park_slot(model, fingerprint, engine, int(s["id"]), owners.get(int(s["id"]), ""),
                                    at_unload=True):
                count += 1
        entry = self.entries.get(model)
        if not count or entry is None:
            return None
        log.info("parked %s: %d slot(s) at unload; %d cache(s), %d tokens, %.0f MB in all", model, count,
                 len(entry.slots), entry.tokens, entry.bytes / 1e6)
        return entry

    async def _restore_one(self, entry: Parked, ps: ParkedSlot, engine, slot: int) -> int:
        target = self.slot_dir(entry.model, entry.fingerprint)
        started = time.monotonic()
        try:
            if ps.on_disk:
                shutil.copyfile(self._disk(entry.model, entry.fingerprint) / ps.file, target / ps.file)
            r = await engine.restore_slot(slot, ps.file)
            restored = int(r.get("n_restored") or 0)
        except Exception as exc:
            log.warning("restoring %s into slot %d failed: %s", entry.model, slot, exc)
            restored = 0
        # Live in the engine now (or useless); the file would only go stale.
        self._drop(entry, ps, "restored" if restored else "failed", seconds=time.monotonic() - started)
        return restored

    async def restore_session(self, model: str, fingerprint: str, engine, session: str, slot: int) -> int:
        """Restore ``session``'s parked cache into ``slot``; tokens restored."""
        entry = self.entries.get(model)
        if entry is None:
            return 0
        if entry.fingerprint != fingerprint:
            self._entry(model, fingerprint)  # discards
            return 0
        ps = self.get(model, session)
        if ps is None:
            return 0
        return await self._restore_one(entry, ps, engine, slot)

    async def restore(self, model: str, fingerprint: str, engine, parallel: int | None = None,
                      ctx_size: int | None = None) -> tuple[int, dict[int, str]]:
        """Into a freshly loaded engine: the slots parked at unload, each into
        the slot it held. Returns (tokens restored, {slot: session}). Caches
        from other settings (KV type, build) are discarded; caches parked for
        a conversation while the model was loaded wait for it, as do those
        longer than ``ctx_size`` (the conversation makes the context grow)."""
        entry = self.entries.get(model)
        if entry is None:
            return 0, {}
        if entry.fingerprint != fingerprint:
            log.info("%s: parked cache is from other settings; discarded", model)
            self.discard(model)
            return 0, {}
        restored, owners = 0, {}
        for ps in [s for s in entry.slots if s.slot is not None]:
            if parallel is not None and ps.slot >= parallel:
                continue
            if ctx_size is not None and restored + ps.tokens > ctx_size:
                continue
            n = await self._restore_one(entry, ps, engine, ps.slot)
            if n:
                restored += n
                owners[ps.slot] = ps.session
        if restored:
            log.info("restored %s: %d tokens from parked cache", model, restored)
        return restored, owners

    def sweep(self, cooldown: float, ram_budget: int, now: float | None = None) -> None:
        """Delete caches past the cool-down; move the oldest to disk while
        tmpfs holds more than ``ram_budget``."""
        now = now or time.time()
        for model, entry in list(self.entries.items()):
            expired = [ps for ps in entry.slots if now - ps.saved_at > cooldown]
            for ps in expired:
                self._drop(entry, ps, "expired", write=False)
            if expired:
                log.info("%d parked cache(s) of %s expired", len(expired), model)
                self._write_meta(entry)
        in_ram = sorted(((e, ps) for e in self.entries.values() for ps in e.slots if not ps.on_disk),
                        key=lambda pair: pair[1].saved_at)
        total = sum(ps.bytes for _, ps in in_ram)
        for entry, ps in in_ram:
            if total <= ram_budget:
                break
            src = self._ram(entry.model, entry.fingerprint) / ps.file
            dst = self._disk(entry.model, entry.fingerprint)
            try:
                dst.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.move(str(src), dst / ps.file)
            except OSError as exc:
                log.warning("moving parked cache of %s to disk failed: %s", entry.model, exc)
                self._drop(entry, ps, "failed")
            else:
                ps.on_disk = True
                self._write_meta(entry)
            total -= ps.bytes

    def ram_bytes(self) -> int:
        return sum(ps.bytes for e in self.entries.values() for ps in e.slots if not ps.on_disk)

    def summary(self, model: str) -> dict | None:
        entry = self.entries.get(model)
        if entry is None or not entry.slots:
            return None
        return {"slots": len(entry.slots), "tokens": entry.tokens, "bytes": entry.bytes,
                "saved_at": entry.saved_at, "on_disk": entry.on_disk,
                "sessions": sum(1 for s in entry.slots if s.session)}


# ── page cache ───────────────────────────────────────────────────────────────

_libc = None


def _c():
    global _libc
    if _libc is None:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _libc = libc
    return _libc


def resident_fraction(path: Path | str) -> float | None:
    """Share of the file's pages in the page cache (0..1); None if unknown."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 1.0
        libc = _c()
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return None
        try:
            pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * pages)()
            if libc.mincore(addr, size, vec) != 0:
                return None
            data = bytes(vec)
            return 1.0 - data.count(0) / pages
        finally:
            libc.munmap(addr, size)
    except OSError:
        return None
    finally:
        os.close(fd)


def warm(path: Path | str) -> None:
    """Ask the kernel to read the file into page cache (in the background)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
    except OSError:
        pass
    finally:
        os.close(fd)
