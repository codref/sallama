"""Test helpers: tiny GGUF files and model stores on disk."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from sallama.names import ModelName
from sallama.store import MT_CONFIG, MT_MANIFEST, MT_MODEL, MT_PARAMS, MT_SYSTEM, MT_TEMPLATE, Store


def _s(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def make_gguf(meta: dict, tensors: dict[str, int] | None = None) -> bytes:
    """A GGUF file with the given metadata and tensors ({name: bytes})."""
    tensors = tensors or {}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += _s(key)
        if isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, int):
            out += struct.pack("<IQ", 10, value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        elif isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        elif isinstance(value, list) and all(isinstance(x, str) for x in value):
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_s(x) for x in value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 5, len(value)) + b"".join(struct.pack("<i", x) for x in value)
        else:
            raise TypeError(value)
    offset = 0
    for name, size in tensors.items():
        out += _s(name) + struct.pack("<IQIQ", 1, size, 24, offset)
        offset += size
    if tensors:
        out += b"\0" * (-len(out) % 32) + b"\0" * offset
    return out


def _blob(store: Store, data: bytes) -> dict:
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    path = store.blob_path(digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"digest": digest, "size": len(data)}


def manifest_bytes(store: Store, layers: list[tuple[str, bytes]], config: dict) -> bytes:
    cfg = _blob(store, json.dumps(config).encode())
    manifest = {
        "schemaVersion": 2,
        "mediaType": MT_MANIFEST,
        "config": {"mediaType": MT_CONFIG, **cfg},
        "layers": [{"mediaType": mt, **_blob(store, data)} for mt, data in layers],
    }
    return json.dumps(manifest).encode()


def add_model(
    store: Store, name: str, *, embedding: bool = True, ctx: int = 32768,
    chat_template: str | None = None, system: str | None = None,
    arch: str = "qwen3", dim: int = 1024, pad: int = 0, tensors: dict[str, int] | None = None,
) -> None:
    """``pad``: bytes of filler metadata, to make one model's file larger than another's."""
    meta = {"general.architecture": arch, f"{arch}.context_length": ctx, f"{arch}.embedding_length": dim}
    if pad:
        meta["general.pad"] = "x" * pad
    if embedding:
        meta[f"{arch}.pooling_type"] = 3
    if chat_template:
        meta["tokenizer.chat_template"] = chat_template
    layers = [
        (MT_MODEL, make_gguf(meta, tensors)),
        (MT_TEMPLATE, b"{{ .Prompt }}"),
        (MT_PARAMS, json.dumps({"stop": ["<|im_end|>"], "temperature": 0.6}).encode()),
    ]
    if system:
        layers.append((MT_SYSTEM, system.encode()))
    config = {"model_format": "gguf", "model_family": "qwen3", "model_type": "595.78M", "file_type": "Q8_0"}
    store.write_manifest(ModelName.parse(name), manifest_bytes(store, layers, config))


def model_store(tmp: Path) -> Store:
    return Store(tmp / "models")


# ── a simulated GPU box (M6) ─────────────────────────────────────────────────

GB = 10**9


def split_evenly(size: int, devices: list[int], split: tuple[int, ...] = ()) -> dict[int, int]:
    """Bytes per GPU: by ``split`` (%), else the same on each."""
    return {d: size * p // 100 for d, p in zip(devices, split)} if split else {d: size // len(devices) for d in devices}


class FakeGpuHost:
    """GPU memory as a ledger, for scheduler tests that need real contention.

    - ``sizes``: bytes a model's engine takes (split evenly over its GPUs);
      on the CPU it takes no GPU memory at all.
    - An engine that does not fit raises ``OutOfMemory`` at start, or with
      ``fit`` on (llama-server ``--fit``) loads with layers moved to RAM and
      says so in ``offload()``.
    - ``external``: bytes per GPU held by processes sallama did not start;
      ``before_alloc`` (async, called with the spec) runs between the
      scheduler's decision and the allocation, to change the world mid-load.
    - ``grow(pid, gpu, bytes)``: an engine's working memory grows after load.
    - ``freeze()``: the reader keeps returning the current figures (stale
      nvidia-smi) until ``thaw()``.

    Pass ``host.engine`` as the manager's engine_factory and ``host.read`` as
    its gpu_reader.
    """

    def __init__(self, sizes: dict[str, int], totals: dict[int, int] | None = None, *,
                 layers: int = 40, fit: bool = False):
        self.sizes = sizes
        self.totals = totals or {0: 16 * GB, 1: 16 * GB}
        self.layers = layers
        self.fit = fit
        self.expert_layer: dict[str, int] = {}  # model: bytes of experts per layer (--n-cpu-moe leaves them in RAM)
        self.external: dict[int, int] = {}
        self.links: dict[int, float] = {}  # bytes/s between RAM and a GPU
        self.engines: list = []
        self.before_alloc = None
        self.next_pid = 5000
        self._frozen: list[dict] | None = None

    def used(self, gpu: int) -> int:
        return self.external.get(gpu, 0) + sum(e.vram.get(gpu, 0) for e in self.engines if e.alive)

    def free(self, gpu: int) -> int:
        return self.totals[gpu] - self.used(gpu)

    def _snapshot(self) -> list[dict]:
        out = []
        for gpu, total in sorted(self.totals.items()):
            pids = {e.pid: e.vram[gpu] for e in self.engines if e.alive and e.vram.get(gpu)}
            out.append({"index": gpu, "name": "fake", "total": total, "used": self.used(gpu),
                        "util": 0, "temp": 40, "pids": pids, "link": self.links.get(gpu)})
        return out

    def read(self) -> list[dict]:
        return [dict(g, pids=dict(g["pids"])) for g in self._frozen] if self._frozen is not None \
            else self._snapshot()

    def freeze(self) -> None:
        self._frozen = self._snapshot()

    def thaw(self) -> None:
        self._frozen = None

    def grow(self, pid: int, gpu: int, nbytes: int) -> None:
        from sallama.engine import OutOfMemory

        engine = next(e for e in self.engines if e.pid == pid)
        if self.free(gpu) < nbytes:
            raise OutOfMemory(f"{engine.spec.name}: CUDA out of memory (working memory)")
        engine.vram[gpu] = engine.vram.get(gpu, 0) + nbytes

    def engine(self, spec):
        return FakeGpuEngine(self, spec)


class FakeGpuEngine:
    """An engine on a ``FakeGpuHost``: takes its memory at start."""

    def __init__(self, host: FakeGpuHost, spec):
        self.host, self.spec = host, spec
        self.alive = False
        self.pid = None
        self.loaded_at = 0.0
        self.load_seconds = 0.0
        self.vram: dict[int, int] = {}
        self._offload: tuple[int, int] | None = None
        host.engines.append(self)

    def size(self) -> int:
        name = self.spec.name.rpartition("@")[0] if "@" in self.spec.name else self.spec.name
        return self.host.sizes.get(name, GB) - self.spec.cpu_moe * self.host.expert_layer.get(name, 0)

    async def start(self):
        import time

        from sallama.engine import OutOfMemory
        from sallama.scheduler import devices_of

        if self.host.before_alloc is not None:
            await self.host.before_alloc(self.spec)
        if (self.spec.device or "").lower() == "cpu":
            self.vram = {}
        else:
            devs = devices_of(self.spec.device, len(self.host.totals))
            need = split_evenly(self.size(), devs, self.spec.split)
            short = {d: b - self.host.free(d) for d, b in need.items() if b > self.host.free(d)}
            if short and not self.host.fit:
                raise OutOfMemory(f"{self.spec.name} does not fit in free GPU memory "
                                  f"(cudaMalloc failed: out of memory on {sorted(short)})")
            self.vram = {d: min(b, max(0, self.host.free(d))) for d, b in need.items()}
            on_gpu = sum(self.vram.values()) / sum(need.values())
            n = self.host.layers
            self._offload = (int(n * on_gpu), n)
        self.host.next_pid += 1
        self.pid = self.host.next_pid
        self.alive, self.loaded_at, self.load_seconds = True, time.time(), 0.1

    def offload(self):
        return self._offload

    async def stop(self):
        self.alive = False
        self.vram = {}

    async def request(self, path, body):
        return {"object": "chat.completion", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    async def embed(self, inputs):
        return [[0.0, 1.0] for _ in inputs], 1
