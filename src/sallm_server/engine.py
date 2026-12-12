"""One llama-server process per loaded model.

Each engine is its own process: killing it is the only reliable way to give
all of its GPU memory back, and a crash takes down one model, not the server.
"""

from __future__ import annotations

import asyncio
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import EngineSettings


class EngineError(RuntimeError):
    pass


class InputTooLong(EngineError):
    pass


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
    extra_args: list[str] = field(default_factory=list)

    @property
    def ctx_per_slot(self) -> int:
        return max(1, self.ctx_size // max(1, self.parallel))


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
        "--n-gpu-layers", "999",
        "--flash-attn", "auto",
    ]
    if spec.device:
        argv += ["--device", spec.device]
    if spec.kind == "embedding":
        # A whole input must fit in one physical batch to be embedded.
        argv += [
            "--embeddings",
            "--batch-size", str(spec.ctx_per_slot),
            "--ubatch-size", str(spec.ctx_per_slot),
        ]
    if spec.projector:
        argv += ["--mmproj", str(spec.projector)]
    return argv + list(spec.extra_args)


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

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    async def start(self) -> None:
        self.port = free_port()
        argv = build_argv(self.spec, self.settings.llama_server, self.port)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.settings.env}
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
                raise EngineError(
                    f"llama-server for {self.spec.name} exited "
                    f"(code {self.proc.returncode}):\n{self.log_tail()}"
                )
            try:
                resp = await self._client.get("/health", timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.2)
        raise EngineError(f"{self.spec.name} did not load within {timeout:.0f}s:\n{self.log_tail()}")

    def log_tail(self, lines: int = 20) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])
        except FileNotFoundError:
            return ""

    async def stop(self) -> None:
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

    # ── requests ─────────────────────────────────────────────────────────
    async def tokenize(self, text: str) -> list[int]:
        resp = await self._client.post("/tokenize", json={"content": text})
        resp.raise_for_status()
        return list(resp.json()["tokens"])

    async def embed(self, inputs: list) -> tuple[list[list[float]], int]:
        """Normalised vectors (llama-server default) and prompt token count.

        ``inputs`` items are strings or token-id lists.
        """
        resp = await self._client.post("/v1/embeddings", json={"input": inputs})
        if resp.status_code >= 400:
            text = resp.text
            if "too large" in text or "exceed" in text:
                raise InputTooLong(text)
            raise EngineError(f"embedding failed ({resp.status_code}): {text}")
        body = resp.json()
        data = sorted(body["data"], key=lambda d: d["index"])
        usage = body.get("usage") or {}
        return [d["embedding"] for d in data], int(usage.get("prompt_tokens", 0))
