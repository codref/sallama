"""Cool-down: keep an unloaded model cheap to bring back (PLAN.md §5).

1. Parked prompt caches. Before a chat model's engine stops, each slot that
   holds a cache is saved (llama-server ``/slots/{id}?action=save``) into a
   folder on tmpfs named by model and settings fingerprint. When the model
   loads again with the same settings, the slots are restored before the
   first request, so a conversation continues where it was instead of
   reprocessing its whole prompt. Measured 2026-12-12 (gemma4:e2b, CPU,
   3k-token prompt): after a restart 3,037 of 3,056 tokens reused, against 0
   without; save 7 ms, restore 5 ms, 30 MB.
   Kept for the cool-down; beyond the RAM budget the oldest move to disk.
   The folders outlive the server process, so a restart keeps them too.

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

log = logging.getLogger(__name__)

META = "parked.json"


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


@dataclass
class ParkedSlot:
    slot: int
    tokens: int
    bytes: int


@dataclass
class Parked:
    model: str
    fingerprint: str
    saved_at: float
    slots: list[ParkedSlot] = field(default_factory=list)
    on_disk: bool = False

    @property
    def bytes(self) -> int:
        return sum(s.bytes for s in self.slots)

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.slots)


class Parking:
    """Parked prompt caches, one entry per model (its last unload)."""

    def __init__(self, ram_dir: Path, disk_dir: Path):
        self.ram_dir = ram_dir
        self.disk_dir = disk_dir
        self.entries: dict[str, Parked] = {}
        self._scan()

    def slot_dir(self, model: str, fingerprint: str) -> Path:
        """The folder an engine with these settings saves into (made here)."""
        path = self.ram_dir / _safe(model) / fingerprint
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        return path

    def _disk(self, model: str, fingerprint: str) -> Path:
        return self.disk_dir / _safe(model) / fingerprint

    def _scan(self) -> None:
        """Pick up caches parked before a restart."""
        for root, on_disk in ((self.disk_dir, True), (self.ram_dir, False)):
            for meta in root.glob(f"*/*/{META}"):
                try:
                    raw = json.loads(meta.read_text())
                    entry = Parked(raw["model"], raw["fingerprint"], float(raw["saved_at"]),
                                   [ParkedSlot(**s) for s in raw["slots"]], on_disk)
                except (OSError, ValueError, KeyError, TypeError):
                    shutil.rmtree(meta.parent, ignore_errors=True)
                    continue
                old = self.entries.get(entry.model)
                if old is None or old.saved_at < entry.saved_at:
                    self.entries[entry.model] = entry

    def discard(self, model: str) -> None:
        entry = self.entries.pop(model, None)
        if entry is not None:
            for path in (self.ram_dir / _safe(model) / entry.fingerprint, self._disk(model, entry.fingerprint)):
                for f in path.glob("slot*.bin"):
                    f.unlink(missing_ok=True)
                (path / META).unlink(missing_ok=True)

    async def park(self, model: str, fingerprint: str, engine) -> Parked | None:
        """Save every slot of ``engine`` that holds a cache. Replaces what was
        parked for this model before."""
        try:
            slots = await engine.slots()
        except Exception as exc:  # engine gone or no /slots: nothing to save
            log.warning("parking %s: cannot list slots: %s", model, exc)
            return None
        self.discard(model)
        entry = Parked(model, fingerprint, time.time())
        for s in slots:
            if s.get("is_processing") or not s.get("n_prompt_tokens"):
                continue
            try:
                r = await engine.save_slot(int(s["id"]), f"slot{s['id']}.bin")
            except Exception as exc:
                log.warning("parking %s slot %s failed: %s", model, s["id"], exc)
                continue
            if r.get("n_saved"):
                entry.slots.append(ParkedSlot(int(s["id"]), int(r["n_saved"]), int(r.get("n_written") or 0)))
        if not entry.slots:
            return None
        folder = self.slot_dir(model, fingerprint)
        (folder / META).write_text(json.dumps(asdict(entry)))
        self.entries[model] = entry
        log.info("parked %s: %d slot(s), %d tokens, %.0f MB", model, len(entry.slots), entry.tokens,
                 entry.bytes / 1e6)
        return entry

    async def restore(self, model: str, fingerprint: str, engine) -> int:
        """Restore parked slots into a freshly loaded engine; tokens restored.

        A cache from other settings (context, KV type, build) is discarded."""
        entry = self.entries.get(model)
        if entry is None:
            return 0
        if entry.fingerprint != fingerprint:
            log.info("%s: parked cache is from other settings; discarded", model)
            self.discard(model)
            return 0
        target = self.slot_dir(model, fingerprint)
        if entry.on_disk:
            src = self._disk(model, fingerprint)
            for s in entry.slots:
                shutil.copyfile(src / f"slot{s.slot}.bin", target / f"slot{s.slot}.bin")
        restored = 0
        for s in entry.slots:
            try:
                r = await engine.restore_slot(s.slot, f"slot{s.slot}.bin")
                restored += int(r.get("n_restored") or 0)
            except Exception as exc:
                log.warning("restoring %s slot %d failed: %s", model, s.slot, exc)
        self.discard(model)  # live in the engine now; the files would only go stale
        log.info("restored %s: %d tokens from parked cache", model, restored)
        return restored

    def sweep(self, cooldown: float, ram_budget: int, now: float | None = None) -> None:
        """Delete caches past the cool-down; move the oldest to disk while
        tmpfs holds more than ``ram_budget``."""
        now = now or time.time()
        for model, entry in list(self.entries.items()):
            if now - entry.saved_at > cooldown:
                log.info("parked cache of %s expired", model)
                self.discard(model)
        in_ram = sorted((e for e in self.entries.values() if not e.on_disk), key=lambda e: e.saved_at)
        total = sum(e.bytes for e in in_ram)
        for entry in in_ram:
            if total <= ram_budget:
                break
            src = self.ram_dir / _safe(entry.model) / entry.fingerprint
            dst = self._disk(entry.model, entry.fingerprint)
            try:
                dst.mkdir(parents=True, exist_ok=True, mode=0o700)
                for f in [*src.glob("slot*.bin"), src / META]:
                    if f.exists():
                        shutil.move(str(f), dst / f.name)
            except OSError as exc:
                log.warning("moving parked cache of %s to disk failed: %s", entry.model, exc)
                self.discard(entry.model)
            else:
                entry.on_disk = True
            total -= entry.bytes

    def ram_bytes(self) -> int:
        return sum(e.bytes for e in self.entries.values() if not e.on_disk)

    def summary(self, model: str) -> dict | None:
        entry = self.entries.get(model)
        if entry is None:
            return None
        return {"slots": len(entry.slots), "tokens": entry.tokens, "bytes": entry.bytes,
                "saved_at": entry.saved_at, "on_disk": entry.on_disk}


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
