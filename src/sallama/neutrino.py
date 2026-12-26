"""Neutrino models (Fermion Research) as a sallama engine (M7, modules.py).

``fermion serve`` speaks the OpenAI API, so this is a llama-server with
another command line and these differences:

- thinking is ``reasoning_effort`` (none, low, medium, high);
- no ``/slots`` or ``/tokenize``: it keeps the prompt cache itself, and the
  manager neither parks its conversations nor pins them to slots;
- no ``timings`` in replies: they are measured here;
- it takes a smaller context without failing when memory is short, which
  counts as not fitting (the scheduler then makes room).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from . import modules
from .engine import EngineError, LlamaServer, ModelSpec, OutOfMemory, device_env

# Always the 4-bit cache: 131k tokens in 9.6 GB instead of 12, as fast, and
# the standard one forgets long prompts at 131k (M7 phase 0).
KV_MODE = "compact"
_EFFORTS = {"none": "none", "off": "none", "minimal": "low", "low": "low", "medium": "medium",
            "high": "high", "xhigh": "high", "max": "high"}
# What llama-server takes and this server does not.
_DROP = ("id_slot", "cache_prompt", "chat_template_kwargs", "timings_per_token", "return_progress", "top_k", "min_p",
         "typical_p", "repeat_penalty", "repeat_last_n", "mirostat", "mirostat_eta", "mirostat_tau", "n_predict")


def adapt(body: dict) -> dict:
    """A llama-server request as this server takes it."""
    out = {k: v for k, v in body.items() if k not in _DROP}
    kwargs = body.get("chat_template_kwargs") or {}
    effort = kwargs.get("reasoning_effort") or body.get("reasoning_effort")
    if kwargs.get("enable_thinking") is False:
        effort = "none"
    if isinstance(effort, str):
        effort = _EFFORTS.get(effort.strip().lower(), "medium")
    if effort is not None:
        out["reasoning_effort"] = effort
    limit = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict")
    out.pop("max_tokens", None)
    out.pop("max_completion_tokens", None)
    if isinstance(limit, int) and limit > 0:  # -1: no limit, for llama-server
        out["max_tokens"] = limit
    if isinstance(out.get("temperature"), (int, float)):
        out["temperature"] = min(2.0, max(0.0, out["temperature"]))
    if isinstance(out.get("top_p"), (int, float)) and not 0 < out["top_p"] <= 1:
        del out["top_p"]
    if isinstance(out.get("seed"), int) and out["seed"] < 0:  # -1: random
        del out["seed"]
    return out


def timings(usage: dict, prompt_s: float, reply_s: float) -> dict:
    """llama-server's ``timings``, from the usage and the clock."""
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    read = max(0, int(usage.get("prompt_tokens") or 0) - cached)
    wrote = int(usage.get("completion_tokens") or 0)
    return {"prompt_n": read, "cache_n": cached, "prompt_ms": round(prompt_s * 1000, 1),
            "prompt_per_second": round(read / prompt_s, 1) if prompt_s > 0 else 0.0,
            "predicted_n": wrote, "predicted_ms": round(reply_s * 1000, 1),
            "predicted_per_second": round(wrote / reply_s, 1) if reply_s > 0 else 0.0}


class _Timed:
    """A streamed reply whose usage event gains ``timings``."""

    def __init__(self, resp: httpx.Response, started: float):
        self._resp, self._started = resp, started

    def __getattr__(self, name):
        return getattr(self._resp, name)

    async def aiter_lines(self) -> AsyncIterator[str]:
        first = last = 0.0
        async for line in self._resp.aiter_lines():
            if line.startswith("data:") and "[DONE]" not in line:
                try:
                    event = json.loads(line[5:])
                except json.JSONDecodeError:
                    event = {}
                delta = next(((c.get("delta") or c) for c in event.get("choices") or []), {})
                if any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls", "text")):
                    last = time.monotonic()
                    first = first or last
                if event.get("usage"):
                    now = time.monotonic()
                    event["timings"] = timings(event["usage"], (first or now) - self._started,
                                               (last - first) if last > first else 0.0)
                    line = "data: " + json.dumps(event, ensure_ascii=False)
            yield line

    async def aiter_raw(self) -> AsyncIterator[bytes]:
        async for line in self.aiter_lines():
            yield line.encode() + b"\n"


class NeutrinoServer(LlamaServer):
    def __init__(self, spec: ModelSpec, settings, log_dir: Path):
        super().__init__(spec, settings.engine, log_dir)
        self.home = Path(settings.home)
        self.accepted = settings.modules.accept_licenses

    @property
    def root(self) -> Path:
        return modules.module_dir(self.home, self.spec.backend)

    def argv(self, port: int) -> list[str]:
        modules.check_license(self.spec.backend, self.accepted)
        python = modules.python(self.home, self.spec.backend)
        if not python.exists():
            raise EngineError(f"{self.spec.name} needs a module: sallama module install {self.spec.backend}")
        argv = [str(python.with_name("fermion")), "serve", self.spec.source, "--host", "127.0.0.1", "--port", str(port),
                "--ctx", str(self.spec.ctx_size), "--kv", KV_MODE, "--parallel", str(self.spec.parallel)]
        if self.spec.draft is None:
            argv.append("--no-spec")
        return argv + list(self.spec.extra_args)

    def _link_weights(self) -> Path:
        """Its server looks for files by name: links to the store's blobs."""
        folder = self.root / "weights"
        folder.mkdir(parents=True, exist_ok=True)
        wanted = {f["name"]: path for f in modules.MODELS[self.spec.source]["files"]
                  for path in (self.spec.weights, self.spec.draft) if path and path.name.endswith(f["sha256"])}
        for name, target in wanted.items():
            link = folder / name
            if not (link.is_symlink() and link.resolve() == target.resolve()):
                link.unlink(missing_ok=True)
                link.symlink_to(target.resolve())
        return folder

    def env(self) -> dict[str, str]:
        # Offline: the weights are here, and it would otherwise contact
        # Hugging Face at start. No request log: ours has what is needed.
        return {**os.environ, **device_env(self.spec.device)[0],
                "FERMION_MODEL_DIR": str(self._link_weights()), "FERMION_HOME": str(self.root / "state"),
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "FERMION_NO_REQUEST_LOG": "1"}

    def load_failed(self, code: int | None, log_tail: str) -> EngineError:
        lines = [l.strip() for l in log_tail.strip().splitlines() if l.strip()]
        detail = " | ".join(lines[-3:])[-600:] or "no log"
        text = log_tail.lower()
        if any(s in text for s in ("out of memory", "not enough free gpu memory", "alloc_failed")):
            return OutOfMemory(f"{self.spec.name} does not fit in free GPU memory ({detail})")
        return EngineError(f"the {self.spec.backend} server for {self.spec.name} exited (code {code}): {detail}")

    async def _wait_ready(self, timeout: float) -> None:
        await super()._wait_ready(timeout)
        try:
            got = int((await self._client.get("/health", timeout=10.0)).json().get("max_seq") or 0)
        except (httpx.HTTPError, ValueError, AttributeError):
            return
        if 0 < got < self.spec.ctx_size:
            raise OutOfMemory(f"{self.spec.name} does not fit in free GPU memory with a context of "
                              f"{self.spec.ctx_size} tokens (it would take {got})")

    def offload(self) -> None:
        return None  # all of it is on the GPU, always

    async def tokenize(self, text: str) -> list[int]:
        raise EngineError(f"{self.spec.name} has no tokenizer endpoint")

    async def request(self, path: str, body: dict) -> dict:
        started = time.monotonic()
        reply = await super().request(path, adapt(body))
        if isinstance(reply, dict) and reply.get("usage"):
            # Reading and writing are not told apart without streaming.
            reply["timings"] = timings(reply["usage"], 0.0, time.monotonic() - started)
        return reply

    @contextlib.asynccontextmanager
    async def stream(self, path: str, body: dict) -> AsyncIterator[_Timed]:
        started = time.monotonic()
        async with super().stream(path, adapt(body)) as resp:
            yield _Timed(resp, started)
