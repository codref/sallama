"""Loads models on first use and unloads them when idle.

This is the M1 version: load on demand, keep_alive per model, never unload a
model with requests in flight. Placement and eviction under memory pressure
(the scheduler) come in M2.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from . import gguf
from .config import Settings
from .engine import LlamaServer, ModelSpec
from .store import Model, Store

log = logging.getLogger(__name__)

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")
_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}


def parse_keep_alive(value, default: float) -> float:
    """Seconds to keep a model after its last request. Negative = forever.

    Accepts what Ollama accepts: a number of seconds, or a duration string
    like "30s", "5m", "1h30m", "-1".
    """
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    sign = -1.0 if text.startswith("-") else 1.0
    parts = _DURATION.findall(text.lstrip("-"))
    if not parts or "".join(n + u for n, u in parts) != text.lstrip("-"):
        raise ValueError(f"invalid keep_alive {value!r}")
    return sign * sum(float(n) * _UNITS[u] for n, u in parts)


@dataclass
class Loaded:
    model: Model
    spec: ModelSpec
    engine: LlamaServer
    keep_alive: float
    last_used: float
    inflight: int = 0

    @property
    def expires_at(self) -> float | None:
        if self.keep_alive < 0:
            return None
        return self.last_used + self.keep_alive


class ModelManager:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        engine_factory: Callable[[ModelSpec], LlamaServer] | None = None,
    ):
        self.settings = settings
        self.store = store
        self._engine_factory = engine_factory or (
            lambda spec: LlamaServer(spec, settings.engine, settings.logs_dir)
        )
        self._loaded: dict[str, Loaded] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._meta: dict[str, dict] = {}
        self._reaper: asyncio.Task | None = None

    # ── metadata ─────────────────────────────────────────────────────────
    def metadata(self, model: Model) -> dict:
        """GGUF metadata of the model's weights, cached by digest."""
        path = self.store.weights_path(model)  # named by digest, so a stable key
        key = str(path)
        if key not in self._meta:
            self._meta[key] = gguf.read_metadata(path)
        return self._meta[key]

    def kind(self, model: Model) -> str:
        return "embedding" if gguf.is_embedding_model(self.metadata(model)) else "completion"

    def spec(self, model: Model) -> ModelSpec:
        meta = self.metadata(model)
        kind = self.kind(model)
        ms = self.settings.model_settings(model.name.display, kind)
        trained = int(gguf.arch_value(meta, "context_length") or 0) or 4096
        ctx = min(ms.ctx_size or trained, trained)
        return ModelSpec(
            name=model.name.display,
            kind=kind,
            weights=self.store.weights_path(model),
            ctx_size=ctx,
            parallel=ms.parallel or 1,
            device=ms.device,
            projector=self.store.projector_path(model) if kind != "embedding" else None,
            extra_args=list(ms.extra_args),
        )

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._reaper is None:
            self._reaper = asyncio.create_task(self._reap_loop())

    async def shutdown(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper
            self._reaper = None
        for key in list(self._loaded):
            await self.unload(key)

    def running(self) -> list[Loaded]:
        return [l for l in self._loaded.values() if l.engine.alive]

    @contextlib.asynccontextmanager
    async def use(self, raw_name: str, keep_alive=None) -> AsyncIterator[Loaded]:
        """Yield a loaded model; load it first if needed."""
        model = self.store.get(raw_name)
        key = model.name.display
        ka = parse_keep_alive(keep_alive, self.settings.keep_alive)
        async with self._locks[key]:
            loaded = self._loaded.get(key)
            if loaded is None or not loaded.engine.alive:
                spec = self.spec(model)
                engine = self._engine_factory(spec)
                log.info("loading %s (%s, ctx %d, device %s)", key, spec.kind, spec.ctx_size, spec.device)
                await engine.start()
                loaded = Loaded(model, spec, engine, ka, time.time())
                self._loaded[key] = loaded
            loaded.inflight += 1
            loaded.keep_alive = ka
        try:
            yield loaded
        finally:
            loaded.inflight -= 1
            loaded.last_used = time.time()
            if loaded.keep_alive == 0 and loaded.inflight == 0:
                await self.unload(key)

    async def unload(self, key: str) -> bool:
        async with self._locks[key]:
            loaded = self._loaded.get(key)
            if loaded is None or loaded.inflight > 0:
                return False
            del self._loaded[key]
        log.info("unloading %s", key)
        await loaded.engine.stop()
        return True

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(5)
            now = time.time()
            for key, loaded in list(self._loaded.items()):
                expires = loaded.expires_at
                if not loaded.engine.alive or (
                    loaded.inflight == 0 and expires is not None and expires <= now
                ):
                    await self.unload(key)
