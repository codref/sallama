"""Settings: where models live, how engines start, per-model overrides.

Read from a YAML file (``--config`` or ``$SALLM_SERVER_CONFIG``), then
environment variables, then defaults. Every field has a working default on
this box, so no file is needed to start.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Ollama ships a CUDA build of llama-server for these cards (sm_120). It needs
# the CUDA backend pointed at explicitly; without it it sees no GPU.
_OLLAMA_LIB = Path("/usr/local/lib/ollama")


def _default_home() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "sallm-server"


@dataclass
class EngineSettings:
    """How to start llama-server."""

    llama_server: str = str(_OLLAMA_LIB / "llama-server")
    env: dict[str, str] = field(
        default_factory=lambda: {
            "LD_LIBRARY_PATH": f"{_OLLAMA_LIB / 'cuda_v13'}:{_OLLAMA_LIB}",
            "GGML_BACKEND_PATH": str(_OLLAMA_LIB / "cuda_v13" / "libggml-cuda.so"),
        }
    )
    # Seconds to wait for a model to load before giving up.
    start_timeout: float = 180.0


@dataclass
class ModelSettings:
    """Per-model launch options. Unset fields fall back to the defaults by kind."""

    device: str | None = None  # llama-server device list, e.g. "CUDA1" or "CUDA0,CUDA1"
    ctx_size: int | None = None
    parallel: int | None = None
    extra_args: list[str] = field(default_factory=list)


@dataclass
class Settings:
    home: Path = field(default_factory=_default_home)
    host: str = "127.0.0.1"
    port: int = 11434
    registry: str = "https://registry.ollama.ai"
    # Unload a model this long after its last request (Ollama's keep_alive).
    keep_alive: float = 30 * 60
    engine: EngineSettings = field(default_factory=EngineSettings)
    # Defaults by kind, then per-model overrides keyed by model name.
    # Embeddings match Ollama's tuned settings (q8_0 KV, flash attention) so
    # new vectors line up with ones already stored: identical for short texts,
    # cosine ≈ 0.9995 for longer ones (measured 2026-12-12, qwen3-embedding).
    embedding_defaults: ModelSettings = field(
        default_factory=lambda: ModelSettings(
            device="CUDA1", ctx_size=8192, parallel=1,
            extra_args=["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"],
        )
    )
    # Chat models: 32k context shared by 2 slots, 8-bit KV cache, as tuned for
    # Ollama in M0. Measured 2026-12-12 (bench/cache_bench.py, gemma4:e4b):
    # - one GPU: splitting over both crossed the x4 link, prompt 3x slower;
    #   models too big for one card set device "CUDA0,CUDA1" themselves.
    # - a context checkpoint after every request: sliding-window models
    #   (gemma) can only reuse the cache up to a checkpoint, and the default
    #   spacing (8192 tokens) cut reuse from 87% to 75%. Capped at 8 per
    #   slot; they live in host RAM (~0.2 GB each for gemma4:e4b).
    completion_defaults: ModelSettings = field(
        default_factory=lambda: ModelSettings(
            device="CUDA0", ctx_size=32768, parallel=2,
            extra_args=[
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
                "--checkpoint-min-step", "0", "--ctx-checkpoints", "8",
            ],
        )
    )
    models: dict[str, ModelSettings] = field(default_factory=dict)

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    def model_settings(self, name: str, kind: str) -> ModelSettings:
        base = self.embedding_defaults if kind == "embedding" else self.completion_defaults
        own = self.models.get(name)
        if own is None:
            return base
        return ModelSettings(
            device=own.device or base.device,
            ctx_size=own.ctx_size or base.ctx_size,
            parallel=own.parallel or base.parallel,
            extra_args=[*base.extra_args, *own.extra_args],
        )


def _model_settings(raw: dict | None) -> ModelSettings:
    raw = raw or {}
    return ModelSettings(
        device=raw.get("device"),
        ctx_size=raw.get("ctx_size"),
        parallel=raw.get("parallel"),
        extra_args=list(raw.get("extra_args") or []),
    )


def load_settings(path: str | Path | None = None) -> Settings:
    path = path or os.environ.get("SALLM_SERVER_CONFIG")
    raw: dict = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    s = Settings()
    if "home" in raw:
        s.home = Path(raw["home"]).expanduser()
    s.host = raw.get("host", s.host)
    s.port = int(raw.get("port", s.port))
    s.registry = raw.get("registry", s.registry).rstrip("/")
    s.keep_alive = float(raw.get("keep_alive", s.keep_alive))
    eng = raw.get("engine") or {}
    if "llama_server" in eng:
        s.engine.llama_server = eng["llama_server"]
    if "env" in eng:
        s.engine.env = {str(k): str(v) for k, v in eng["env"].items()}
    if "start_timeout" in eng:
        s.engine.start_timeout = float(eng["start_timeout"])
    if "embedding_defaults" in raw:
        s.embedding_defaults = _model_settings(raw["embedding_defaults"])
    if "completion_defaults" in raw:
        s.completion_defaults = _model_settings(raw["completion_defaults"])
    s.models = {name: _model_settings(m) for name, m in (raw.get("models") or {}).items()}

    if os.environ.get("SALLM_SERVER_HOME"):
        s.home = Path(os.environ["SALLM_SERVER_HOME"]).expanduser()
    if os.environ.get("SALLM_SERVER_HOST"):
        s.host = os.environ["SALLM_SERVER_HOST"]
    if os.environ.get("SALLM_SERVER_PORT"):
        s.port = int(os.environ["SALLM_SERVER_PORT"])
    return s
