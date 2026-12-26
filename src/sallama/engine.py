"""One llama-server process per loaded model.

Each engine is its own process: killing it is the only reliable way to give
all of its GPU memory back, and a crash takes down one model, not the server.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import EngineSettings


class EngineError(RuntimeError):
    pass


class InputTooLong(EngineError):
    pass


class OutOfMemory(EngineError):
    """The model did not fit in the memory left on its device(s)."""


class ImageOutOfMemory(OutOfMemory):
    """The model fitted, the part that reads images (or sound) did not."""


class EngineCrashed(EngineError):
    """The engine died before it answered: the same request may be sent again
    to a new one."""


class ModelUnavailable(OutOfMemory):
    """The model cannot be loaded now (M6): it failed to fit, or its circuit
    breaker is open. HTTP 503 with Retry-After and code model_unavailable."""

    def __init__(self, message: str, *, retry_after: float = 30.0, reason: str = ""):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after + 0.999))
        self.reason = reason
        self.congestion_recorded = True


_OOM_MARKERS = ("out of memory", "unable to allocate", "failed to allocate", "failed to fit")


def load_error(name: str, code: int | None, log_tail: str) -> EngineError:
    """A short error from llama-server's log: its error lines, not the whole log."""
    lines = log_tail.strip().splitlines()
    errors = [line.split(" E ", 1)[-1].strip() for line in lines if " E " in line]
    detail = "; ".join(dict.fromkeys(errors[-4:])) or (lines[-1] if lines else "no log")
    text = log_tail.lower()
    if any(m in text for m in _OOM_MARKERS):
        return OutOfMemory(f"{name} does not fit in free GPU memory ({detail})")
    return EngineError(f"llama-server for {name} exited (code {code}): {detail}")


def image_part_failed(log_text: str) -> str:
    """The error when the image (or audio) part of a model found no memory for
    its work, else "". llama-server goes on without a word, answers text, and
    crashes on the first image (2026-12-25; medgemma2:26b lacked 4 MB of 151).

    Only between the end of the main model's start and "loaded multimodal
    model": a failed buffer before that is retried or ends the engine."""
    head, found, _ = log_text.rpartition("loaded multimodal model")
    if not found:
        return ""
    part = head.rpartition("threadpool init")[2]
    failed = [line.split(" E ", 1)[-1].strip() for line in part.splitlines() if "failed to allocate" in line]
    return "; ".join(dict.fromkeys(failed))


_OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


class UpstreamError(EngineError):
    """llama-server answered a request with an error status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _error_message(text: str) -> str:
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return text.strip()
    err = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err)


@dataclass
class ModelSpec:
    """Everything needed to start a model, resolved from store + settings."""

    name: str
    kind: str  # "embedding" or "completion"
    weights: Path
    ctx_size: int
    parallel: int = 1
    device: str | None = None
    projector: Path | None = None
    draft: Path | None = None  # companion model for speculative decoding
    draft_tokens: int = 3
    extra_args: list[str] = field(default_factory=list)
    # Where llama-server may save and restore slots (parked prompt caches).
    # Derived from the other fields, so not part of equality.
    slot_dir: Path | None = field(default=None, compare=False)
    # sallama picks the slot of each request and parks idle slots
    # itself (session affinity), so the engine's own RAM prompt cache is off:
    # it would clear idle slots on every new task (with --kv-unified), and a
    # cleared slot cannot be parked or kept for its conversation.
    own_slots: bool = False
    # Mixture-of-experts models: how many layers keep their experts in RAM
    # (M7, layout.py). 0: none, or whatever extra_args say.
    cpu_moe: int = 0
    # Share of each GPU (%) when sallama chose it, in place of the
    # --tensor-split in extra_args.
    split: tuple[int, ...] = ()
    # The part that reads images runs on the CPU: the last resort when it does
    # not fit next to the model. Slower for images only.
    image_cpu: bool = False
    # Speech models (speech.py) and module models (modules.py): which worker
    # backend or module, and the model it loads.
    backend: str = ""
    source: str = ""

    def fingerprint(self, engine: str = "") -> str:
        """Identifies the KV layout: a parked cache restores only into an
        engine started with the same weights, KV type and build. Not the GPU,
        the context size or what is offloaded: saved state is host format (M7
        phase 0: saved at 32k, restored at 64k with other experts in RAM, 7914
        of 7919 tokens reused). Nor the number of slots, which share one KV
        pool (M8 phase 3: saved with 2, restored with 3, 603 of 614)."""
        return self._hash([str(self.weights), str(self.draft or ""), str(self.projector or ""),
                           _without_flag(self.extra_args, *SPLIT_FLAGS), engine])

    def memory_id(self, engine: str = "") -> str:
        """Identifies what the engine takes on a GPU, for measured memory."""
        key = [str(self.weights), self.ctx_size, self.parallel, str(self.draft or ""),
               str(self.projector or ""), self.extra_args, engine]
        if self.cpu_moe:
            key.append(self.cpu_moe)
        if self.split:
            key.append(["split", *self.split])
        if self.image_cpu:
            key.append("image_cpu")
        return self._hash(key)

    @staticmethod
    def _hash(key: list) -> str:
        import hashlib

        return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def ctx_per_slot(self) -> int:
        """Longest single request. Chat slots share one KV pool (--kv-unified),
        so any one request may use the whole context."""
        if self.kind != "embedding":
            return self.ctx_size
        return max(1, self.ctx_size // max(1, self.parallel))


CRASH_WAIT = 15.0  # seconds a crashing engine may take to be gone

# How to split over several GPUs: means nothing on one (a layout may move a
# model with a configured split to a single card).
SPLIT_FLAGS = ("--tensor-split", "-ts")
# With experts in RAM, large prompt batches are worth it: the experts are sent
# to the GPU once per batch (gemma4:26b, 15 layers: prompts 653 -> 1567
# tok/s, for 400 MB more on the GPU). They change nothing for the writing
# speed, nor for models fully on the GPU.
OFFLOAD_ARGS = ["--batch-size", "2048", "--ubatch-size", "2048"]


def _without_flag(args: list[str], *names: str) -> list[str]:
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in names:
            skip = True
        elif not a.startswith(tuple(n + "=" for n in names)):
            out.append(a)
    return out


def _die_with_parent() -> None:
    """In the child, before exec: get SIGTERM when the server process dies.

    Covers crashes and kill -9, where shutdown code never runs; otherwise an
    orphaned llama-server would keep holding GPU memory. Linux only.
    """
    try:
        import ctypes
        import signal

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except (OSError, AttributeError):
        pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def device_env(device: str | None) -> tuple[dict[str, str], str | None]:
    """Show the engine only its own GPUs.

    llama-server opens a CUDA context (a few hundred MB) on every GPU it can
    see, used or not. So "CUDA1" becomes CUDA_VISIBLE_DEVICES=1 and, inside
    the engine, CUDA0. Indices follow nvidia-smi (PCI bus order).
    """
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if not device:
        return env, None
    if device.strip().lower() == "cpu":
        # No GPU at all: with any visible, llama-server would still open a
        # CUDA context (a few hundred MB) on each, unseen by the scheduler.
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env, "none"
    ids = [d.strip().upper().removeprefix("CUDA") for d in device.split(",") if d.strip()]
    if not all(i.isdigit() for i in ids):
        return env, device  # something else (e.g. Vulkan0): pass through
    env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    return env, ",".join(f"CUDA{n}" for n in range(len(ids)))


def build_argv(spec: ModelSpec, binary: str, port: int) -> list[str]:
    argv = [
        binary,
        "--model", str(spec.weights),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", spec.name,
        "--no-webui",
        "--ctx-size", str(spec.ctx_size),
        "--parallel", str(spec.parallel),
        # No --n-gpu-layers: with --fit (on by default) llama-server puts as
        # much on the GPU(s) as fits and the rest in RAM; forcing all layers
        # makes a model larger than the cards fail to load.
    ]
    _, device = device_env(spec.device)
    if device:
        argv += ["--device", device]
    if spec.kind == "embedding":
        # A whole input must fit in one physical batch to be embedded.
        argv += [
            "--embeddings",
            "--batch-size", str(spec.ctx_per_slot),
            "--ubatch-size", str(spec.ctx_per_slot),
        ]
    else:
        # Slots share one KV pool: one long conversation can use all of it,
        # and a second, short request (a helper call) still fits beside it.
        argv += ["--kv-unified", "--jinja"]
    if spec.projector:
        argv += ["--mmproj", str(spec.projector)]
        if spec.image_cpu:
            argv.append("--no-mmproj-offload")
    if spec.slot_dir:
        argv += ["--slot-save-path", str(spec.slot_dir)]
    if spec.own_slots:
        argv += ["--cache-ram", "0"]
    if spec.draft:
        # Ollama's draft layers (e.g. gemma4-assistant) attach to the main
        # model's context like built-in MTP heads; as a plain draft model
        # the engine aborts. gemma4:26b: 116 -> 169-193 tok/s, ~60% accepted.
        argv += ["--model-draft", str(spec.draft), "--spec-type", "draft-mtp",
                 "--spec-draft-n-max", str(spec.draft_tokens)]
    extra = list(spec.extra_args)
    if spec.cpu_moe:
        argv += ["--n-gpu-layers", "99", "--n-cpu-moe", str(spec.cpu_moe), *OFFLOAD_ARGS]
    if spec.split or (spec.device and "," not in spec.device):
        extra = _without_flag(extra, *SPLIT_FLAGS)
    if spec.split:
        argv += ["--tensor-split", ",".join(map(str, spec.split))]
    return argv + extra


class LlamaServer:
    def __init__(self, spec: ModelSpec, settings: EngineSettings, log_dir: Path):
        self.spec = spec
        self.settings = settings
        self.log_path = log_dir / f"{spec.name.replace('/', '_').replace(':', '_')}.log"
        self.port = 0
        self.proc: asyncio.subprocess.Process | None = None
        self.loaded_at = 0.0
        self.load_seconds = 0.0
        self._client: httpx.AsyncClient | None = None
        self._log_start = 0
        self._stopping = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def argv(self, port: int) -> list[str]:
        return build_argv(self.spec, self.settings.llama_server, port)

    def env(self) -> dict[str, str]:
        return {**os.environ, **self.settings.env, **device_env(self.spec.device)[0]}

    def load_failed(self, code: int | None, log_tail: str) -> EngineError:
        return load_error(self.spec.name, code, log_tail)

    async def start(self) -> None:
        self.port = free_port()
        argv = self.argv(self.port)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_start = self.log_path.stat().st_size if self.log_path.exists() else 0
        env = self.env()
        started = time.monotonic()
        with open(self.log_path, "ab") as log:
            log.write(f"\n=== start {time.ctime()}: {' '.join(argv)}\n".encode())
            log.flush()
            self.proc = await asyncio.create_subprocess_exec(
                *argv, stdout=log, stderr=asyncio.subprocess.STDOUT, env=env,
                start_new_session=True, preexec_fn=_die_with_parent,
            )
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=600.0)
        try:
            await self._wait_ready(self.settings.start_timeout)
        except BaseException:
            await self.stop()
            raise
        self.loaded_at = time.time()
        self.load_seconds = time.monotonic() - started

    async def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive:
                raise self.load_failed(self.proc.returncode, self.log_tail(2000))
            try:
                resp = await self._client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.2)
        else:
            raise EngineError(f"{self.spec.name} did not load within {timeout:.0f}s:\n{self.log_tail()}")
        if self.spec.projector and not self.spec.image_cpu:
            failed = image_part_failed(self.log_tail(2000))
            if failed:
                raise ImageOutOfMemory(f"the image part of {self.spec.name} does not fit in free GPU memory ({failed})")

    def offload(self) -> tuple[int, int] | None:
        """(layers on the GPU, layers in all) from this start's log, as
        llama-server prints them ("offloaded 30/49 layers to GPU"); None if
        it did not say. Fewer than all: --fit put the rest in RAM."""
        found = _OFFLOAD.findall(self.log_tail(2000))
        return (int(found[-1][0]), int(found[-1][1])) if found else None

    def log_tail(self, lines: int = 20) -> str:
        """Last lines written since this start (the file keeps older runs)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self._log_start)
                text = f.read().decode(errors="replace")
        except FileNotFoundError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    async def _lost(self, exc: httpx.TransportError) -> EngineError:
        """What a broken connection to the engine means. A process that
        crashes lives on while its core is written (0.2 to a few seconds) and
        holds its GPU memory until then, so its end is waited for."""
        if isinstance(exc, httpx.TimeoutException):
            return EngineError(f"{self.spec.name} did not answer in time")
        if self._stopping or self.proc is None:
            return EngineError(f"{self.spec.name} was unloaded while it worked on this request")
        try:
            code = await asyncio.wait_for(self.proc.wait(), CRASH_WAIT)
        except asyncio.TimeoutError:
            return EngineError(f"lost the connection to the engine of {self.spec.name}: {exc}")
        if self._stopping:
            return EngineError(f"{self.spec.name} was unloaded while it worked on this request")
        last = self.log_tail(1).strip()
        return EngineCrashed(f"the engine of {self.spec.name} crashed (code {code}){f': {last[:200]}' if last else ''}")

    async def stop(self) -> None:
        self._stopping = True
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self.proc is None or self.proc.returncode is not None:
            return
        self.proc.terminate()
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=15)
        except asyncio.TimeoutError:
            self.proc.kill()
            await self.proc.wait()

    # ── slots (parking) ──────────────────────────────────────────────────
    async def slots(self) -> list[dict]:
        """Each slot: id, is_processing, and n_prompt_tokens when it holds a cache."""
        resp = await self._client.get("/slots", timeout=10.0)
        resp.raise_for_status()
        return list(resp.json())

    async def save_slot(self, slot: int, filename: str) -> dict:
        """Write a slot's cache to ``slot_dir/filename``: n_saved tokens, n_written bytes."""
        return await self.request(f"/slots/{slot}?action=save", {"filename": filename})

    async def restore_slot(self, slot: int, filename: str) -> dict:
        return await self.request(f"/slots/{slot}?action=restore", {"filename": filename})

    async def erase_slot(self, slot: int) -> dict:
        """Free a slot's share of the KV pool (n_erased tokens)."""
        return await self.request(f"/slots/{slot}?action=erase", {})

    # ── requests ─────────────────────────────────────────────────────────
    async def tokenize(self, text: str) -> list[int]:
        resp = await self._client.post("/tokenize", json={"content": text})
        resp.raise_for_status()
        return list(resp.json()["tokens"])

    async def embed(self, inputs: list) -> tuple[list[list[float]], int]:
        """Normalised vectors (llama-server default) and prompt token count.

        ``inputs`` items are strings or token-id lists.
        """
        try:
            resp = await self._client.post("/v1/embeddings", json={"input": inputs})
        except httpx.TransportError as exc:
            raise await self._lost(exc) from exc
        if resp.status_code >= 400:
            text = resp.text
            if "too large" in text or "exceed" in text:
                raise InputTooLong(text)
            raise EngineError(f"embedding failed ({resp.status_code}): {text}")
        body = resp.json()
        data = sorted(body["data"], key=lambda d: d["index"])
        usage = body.get("usage") or {}
        return [d["embedding"] for d in data], int(usage.get("prompt_tokens", 0))

    async def request(self, path: str, body: dict) -> dict:
        try:
            resp = await self._client.post(path, json=body)
        except httpx.TransportError as exc:
            raise await self._lost(exc) from exc
        if resp.status_code >= 400:
            raise UpstreamError(resp.status_code, _error_message(resp.text))
        return resp.json()

    @contextlib.asynccontextmanager
    async def stream(self, path: str, body: dict) -> AsyncIterator[httpx.Response]:
        """Open a streamed request; an error status raises here, before any
        byte reaches the client. Leaving the block closes the connection,
        which makes llama-server stop generating.
        """
        answering = False
        try:
            async with self._client.stream("POST", path, json=body) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode(errors="replace")
                    raise UpstreamError(resp.status_code, _error_message(text))
                answering = True
                yield resp
        except httpx.TransportError as exc:
            if answering:
                raise
            raise await self._lost(exc) from exc
