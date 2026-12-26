"""Settings: where models live, how engines start, per-model overrides.

Read from a YAML file (``--config`` or ``$SALLAMA_CONFIG``), then
environment variables, then defaults. Every field has a working default on
this box, so no file is needed to start.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .engines import OLLAMA_LIB as _OLLAMA_LIB
from .engines import default_root, engine_env
from .layout import parse_offload
from .scheduler import Rule, check_priority


SPEECH_KINDS = ("stt", "tts", "diarize", "voiceprint")  # speech.FAMILIES

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")
_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}


def parse_keep_alive(value, default: float) -> float:
    """Seconds to keep a model after its last request. Negative = forever.

    Accepts what Ollama accepts: a number of seconds, or a duration string
    like "30s", "5m", "1h30m", "-1".
    """
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid keep_alive {value!r}")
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


# The project was called sallm-server until 2026-12-13. Existing installs keep
# working: a legacy config/data folder is used while the new one does not exist
# (move it with `mv ~/.local/share/sallm-server ~/.local/share/sallama`), and
# the old SALLM_SERVER_* variables are read when the SALLAMA_* ones are unset.
LEGACY_NAME = "sallm-server"


def env(name: str) -> str | None:
    """$SALLAMA_<name>, else the legacy $SALLM_SERVER_<name>."""
    return os.environ.get(f"SALLAMA_{name}") or os.environ.get(f"SALLM_SERVER_{name}") or None


def _new_or_legacy(base: Path) -> Path:
    new, old = base / "sallama", base / LEGACY_NAME
    return old if not new.exists() and old.exists() else new


def default_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return _new_or_legacy(Path(xdg)) / "config.yaml"


SYSTEM_RUN_DIR = Path("/run/sallama")  # RuntimeDirectory of the system service
_LEGACY_RUN_DIR = Path("/run/sallm-server")


def _default_socket() -> Path:
    # The system service has no XDG_RUNTIME_DIR; its folder exists while it
    # runs, so server and CLI agree on the socket either way.
    for d in (SYSTEM_RUN_DIR, _LEGACY_RUN_DIR):
        if d.is_dir():
            return d / "admin.sock"
    run = os.environ.get("XDG_RUNTIME_DIR")
    return Path(run) / "sallama.sock" if run else _default_home() / "admin.sock"


def _default_home() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return _new_or_legacy(Path(xdg))


@dataclass
class EngineSettings:
    """How to start llama-server."""

    # Default: our pinned copy (`sallama engine install`), else Ollama's.
    llama_server: str = str(_OLLAMA_LIB / "llama-server")
    env: dict[str, str] = field(default_factory=lambda: engine_env(_OLLAMA_LIB))
    # Seconds to wait for a model to load before giving up.
    start_timeout: float = 180.0


def _speech_python() -> str:
    from .speech import default_python

    return default_python()


@dataclass
class SpeechSettings:
    """Speech workers (M4): the Python that runs them and its environment."""

    # An interpreter whose environment has torch, NeMo, faster-whisper,
    # kokoro and parakeet's pawn_core / pawn_diarize (the worker reuses
    # parakeet's loading code). Default: parakeet's venv, if present.
    python: str = field(default_factory=_speech_python)
    # Extra environment for the workers, e.g. HF_HUB_CACHE, HF_TOKEN.
    env: dict[str, str] = field(default_factory=dict)
    # Model for each family when a request names none or an OpenAI model
    # (whisper-1, tts-1); otherwise the first installed one.
    defaults: dict[str, str] = field(default_factory=dict)
    # Run a request on the CPU when no GPU has room for it (or it ran out of
    # GPU memory), rather than failing (M4b).
    cpu_fallback: bool = True
    # Honour the client's ``device`` field / X-Sallama-Device header. A model's
    # own ``device`` in ``models:`` always wins.
    client_device: bool = True
    # Long transcriptions are cut at silences and run on two workers at once.
    split: SplitSettings = field(default_factory=lambda: SplitSettings())
    # Models whose licence the owner accepted (tts/xtts-v2: Coqui CPML,
    # non-commercial); they do not load otherwise.
    accept_licenses: list[str] = field(default_factory=list)


@dataclass
class ModulesSettings:
    """Engine modules (M7, modules.py)."""

    # Modules whose licence the owner accepted (neutrino: Fermion Community
    # License); they neither install nor run otherwise.
    accept_licenses: list[str] = field(default_factory=list)


@dataclass
class WatchSettings:
    """Daily check for better models (M9, watch.py)."""

    enabled: bool = True
    # Our model -> the Hugging Face model whose scores stand for it, when its
    # name and file do not say: {"bonsai-2:27b": "Qwen/Qwen3.8-27B"}.
    models: dict[str, str] = field(default_factory=dict)
    # Keep the last so many real requests, text included, in this machine's
    # data folder, to try a new model on them (samples.py). 0: none.
    samples: int = 0


def parse_watch(raw) -> WatchSettings:
    if raw is None:
        return WatchSettings()
    if not isinstance(raw, dict):  # watch: off
        return WatchSettings(enabled=parse_bool(raw))
    w = WatchSettings()
    if raw.get("enabled") is not None:
        w.enabled = parse_bool(raw["enabled"])
    w.models = {str(k): str(v) for k, v in (raw.get("models") or {}).items()}
    if raw.get("samples") is not None:
        w.samples = max(0, int(raw["samples"]))
    return w


@dataclass
class SplitSettings:
    """Parallel chunked transcription (M4b)."""

    min_seconds: float = 600.0  # shorter audio runs as one request
    chunk_seconds: float = 300.0
    max_replicas: int = 2  # workers of the same model at once (one per GPU)
    use_cpu: bool = False  # a CPU worker takes chunks too (slow: it takes fewer)


@dataclass
class ModelSettings:
    """Per-model launch options. Unset fields fall back to the defaults by kind."""

    device: str | None = None  # llama-server device list, e.g. "CUDA1" or "CUDA0,CUDA1"
    ctx_size: int | None = None
    parallel: int | None = None
    extra_args: list[str] = field(default_factory=list)
    keep_alive: float | None = None  # seconds; negative = never unload
    draft: bool | None = None  # speculative decoding with the manifest's draft layer; None = on
    pin: bool | None = None  # always loaded, never evicted or unloaded when idle
    priority: str | None = None  # class of its requests unless a client rule or header says otherwise
    on_congestion: list[str] | None = None  # its own ladder (M6); None: the scheduler's
    # Models that may serve its requests when it cannot be loaded (M6): names,
    # or ["auto"] (a loaded model of the same kind and architecture, not
    # larger); [] or None: none (substitution is opt-in).
    substitutes: list[str] | None = None
    # May run on the CPU when it cannot be loaded on a GPU, and be suggested
    # for (or moved to) the CPU by auto-demote (M6). None: by cpu_kinds and
    # cpu_max_gb.
    cpu_fallback: bool | None = None
    # Mixture-of-experts models (M7): "auto": keep some experts in RAM when
    # that spares unloading a model in use; "off": never; a number: always
    # that many layers. None: the scheduler's.
    offload: str | int | None = None
    # Largest context it may grow to on demand (M7); None: the scheduler's.
    ctx_max: int | None = None


def _default_park_dir() -> Path:
    # tmpfs (half of RAM here): parked prompt caches are written and read at RAM speed.
    return Path("/dev/shm") / f"sallama-{os.getuid()}"


@dataclass
class SchedulerSettings:
    """Eviction, anti-thrash and cool-down knobs (PLAN.md §4, §5)."""

    # A model stays at least this long before a request of the same or a
    # lower class may evict it.
    min_residency: float = 60.0
    # How long an unloaded model stays warm: parked prompt caches kept and
    # its weights held in page cache.
    cooldown: float = 30 * 60
    # Save chat slots before unloading and restore them on reload.
    parking: bool = True
    # Session affinity (M3): each conversation keeps its own slot (id_slot);
    # a slot taken by another conversation is parked first, and restored when
    # its conversation returns. The engine's own RAM prompt cache is turned
    # off (--cache-ram 0): it clears idle slots, so they could not be parked.
    affinity: bool = True
    # Smaller caches are cheaper to recompute than to park.
    park_min_tokens: int = 512
    park_dir: Path = field(default_factory=lambda: _default_park_dir())
    park_ram_bytes: int = 16 * 10**9  # beyond this, the oldest parked caches move to disk
    page_cache_bytes: int = 48 * 10**9  # weights of recently unloaded models kept in RAM
    # RAM left for everything else before warming weights back into page cache.
    ram_reserve_bytes: int = 16 * 10**9
    # Placing a model on another GPU than its default when that avoids an
    # eviction (only for models without a device of their own).
    move_to_fit: bool = True
    # How long a load waits for busy models to finish when nothing else can make room.
    load_wait: float = 60.0
    # Days of memory-congestion events kept on disk (congestion.py).
    congestion_log_days: int = 14
    # Days of the request log (reqlog.py: no text, only hashes); 0 stops
    # recording and leaves what is there.
    request_log_days: int = 90
    # Rules learned from the request log (learn.py): off: fixed rules only;
    # suggest: score them beside today's and report; apply: follow them.
    # Measured speeds replace guesses in both.
    self_tune: str = "suggest"
    # Most slots self_tune may give a chat model whose requests queue (only
    # without a parallel of its own in the settings).
    slots_max: int = 4
    # Keep free per GPU, beyond the estimate, what recent estimates missed
    # by (90th percentile), from 256 MB up to safety_max_bytes.
    safety_adaptive: bool = True
    safety_max_bytes: int = 2 * 10**9
    # What to do when a model cannot be loaded (M6), in order: "substitute"
    # (an already loaded compatible model), "cpu", "refuse" (503). Steps not
    # available yet are skipped; "refuse" is always last.
    on_congestion: list[str] = field(default_factory=lambda: list(LADDER_STEPS))
    # How long a load waits for busy models before stepping down the ladder
    # (load_wait stays the ceiling when only "refuse" is left).
    substitute_after: float = 5.0
    # Circuit breaker per model instance: this many failed loads (out of
    # memory, gave up waiting) within breaker_window refuse it for
    # breaker_cooldown, doubling each time it opens again; 0 turns it off.
    breaker_threshold: int = 3
    breaker_window: float = 10 * 60
    breaker_cooldown: float = 60.0
    # A substituted response names the model asked for ("header": the real
    # one only in X-Sallama-Served-By, for strict clients) or the one that
    # answered ("model").
    substitute_report: str = "header"
    # Models that may run on the CPU unless they say otherwise (cpu_fallback):
    # these kinds, up to this size. A large chat model on the CPU is no remedy.
    cpu_kinds: list[str] = field(default_factory=lambda: ["embedding"])
    cpu_max_bytes: int = 2 * 10**9
    # After auto_demote_threshold congestion events in a day, a model allowed
    # on the CPU is: off: nothing; suggest: a recommendation (UI, admin);
    # apply: moved there (device: cpu, pin: true written to the config).
    auto_demote: str = "suggest"
    auto_demote_threshold: int = 5
    # Experts of mixture-of-experts models in RAM (M7, layout.py), at most
    # this much over all models, and never into ram_reserve_bytes.
    offload: str = "auto"
    offload_max_ram_bytes: int = 48 * 10**9
    # A model used this recently is worth keeping: another one goes partly
    # to RAM rather than unload it. Also how long a model stays in such a
    # layout before moving back to the GPU when there is room.
    offload_protect: float = 10 * 60
    # Chat contexts grow on demand, doubling up to this (or the model's own
    # ctx_max, and never beyond what it was trained for).
    ctx_max: int = 131072


# Scheduler knobs that `sallama scheduler KEY VALUE` and the UI may change.
SCHEDULER_KEYS = {
    "min_residency": "duration", "cooldown": "duration", "parking": "bool", "park_ram_gb": "gb",
    "page_cache_gb": "gb", "ram_reserve_gb": "gb", "move_to_fit": "bool", "load_wait": "duration",
    "affinity": "bool", "park_min_tokens": "int", "default_priority": "priority",
    "congestion_log_days": "int", "request_log_days": "int", "self_tune": "demote", "slots_max": "int", "safety_adaptive": "bool", "safety_max_gb": "gb",
    "on_congestion": "ladder", "substitute_after": "duration", "breaker_threshold": "int",
    "breaker_window": "duration", "breaker_cooldown": "duration", "substitute_report": "report",
    "cpu_kinds": "kinds", "cpu_max_gb": "gb", "auto_demote": "demote", "auto_demote_threshold": "int",
    "offload": "offload", "offload_max_ram_gb": "gb", "offload_protect": "duration", "ctx_max": "ctx",
}

DEMOTE_MODES = ("off", "suggest", "apply")
CPU_KINDS = ("embedding", "completion")


def parse_offload_mode(value) -> str:
    mode = parse_offload(value)
    if not isinstance(mode, str):
        raise ValueError("offload must be auto or off here (a number of layers is set per model)")
    return mode


def parse_kinds(value) -> list[str]:
    if value is None or value is False:
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).replace(";", ",").split(",")
    kinds = [str(i).strip().lower() for i in items if str(i).strip()]
    if kinds in (["none"], ["off"]):
        return []
    for k in kinds:
        if k not in CPU_KINDS:
            raise ValueError(f"cpu_kinds: unknown kind {k!r}; use: {', '.join(CPU_KINDS)}")
    return list(dict.fromkeys(kinds))

SUBSTITUTE_REPORTS = ("header", "model")


def parse_substitutes(value) -> list[str]:
    """"auto", a list or "a:1,b:2"; "off"/"none"/"" is no substitutes."""
    if value is None or value is False:  # YAML reads a bare off/no as false
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).replace(";", ",").split(",")
    names = [str(i).strip() for i in items if str(i).strip()]
    if not names or [n.lower() for n in names] in (["off"], ["none"], ["no"]):
        return []
    if any(n.lower() == "auto" for n in names):
        if len(names) > 1:
            raise ValueError('substitutes: "auto" or a list of models, not both')
        return ["auto"]
    return list(dict.fromkeys(names))

LADDER_STEPS = ("substitute", "cpu", "refuse")


def parse_ladder(value) -> list[str]:
    """Steps from a list or "substitute,cpu,refuse"; "refuse" always ends it."""
    items = value if isinstance(value, (list, tuple)) else str(value).replace(";", ",").split(",")
    steps = []
    for item in items:
        step = str(item).strip().lower()
        if not step:
            continue
        if step not in LADDER_STEPS:
            raise ValueError(f"unknown congestion step {step!r}; use: {', '.join(LADDER_STEPS)}")
        if step not in steps:
            steps.append(step)
    steps = [s for s in steps if s != "refuse"]
    return [*steps, "refuse"]


@dataclass
class Settings:
    home: Path = field(default_factory=_default_home)
    host: str = "127.0.0.1"
    port: int = 11434
    registry: str = "https://registry.ollama.ai"
    # The file edits from the admin API and the UI are saved to.
    config_path: Path = field(default_factory=default_config_path)
    # Admin API (UI, CLI): Unix socket only, never the network.
    admin_socket: Path = field(default_factory=_default_socket)
    # Set from the command line (serve --host/--port); a reload keeps them.
    cli_overrides: dict = field(default_factory=dict)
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
    #   spacing (8192 tokens) cut reuse from 87% to 75%. They live in host
    #   RAM and go into every parked cache (gemma4:26b: 106 MB each).
    #   Capped at 4 per slot (M3, 30-turn bench on gemma4:26b): same reuse
    #   as 8 (90.9% vs 91.1%), parked files 0.66 GB instead of 1.10 GB for
    #   9k tokens; at 2 reuse fell to 61% (each request makes 2, so the one
    #   the next turn needs was gone).
    completion_defaults: ModelSettings = field(
        default_factory=lambda: ModelSettings(
            device="CUDA0", ctx_size=32768, parallel=2,
            extra_args=[
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
                "--checkpoint-min-step", "0", "--ctx-checkpoints", "4",
            ],
        )
    )
    # Speech models: GPU1 with the embedder (GPU0 is for chat), unloaded after
    # 10 idle minutes as parakeet did, and the "speech" class: a waiting
    # transcription is served before chat (PLAN.md §4 rule 2).
    speech_defaults: ModelSettings = field(
        default_factory=lambda: ModelSettings(device="CUDA1", keep_alive=600.0, priority="speech")
    )
    speech: SpeechSettings = field(default_factory=SpeechSettings)
    modules: ModulesSettings = field(default_factory=ModulesSettings)
    watch: WatchSettings = field(default_factory=WatchSettings)
    models: dict[str, ModelSettings] = field(default_factory=dict)
    scheduler: SchedulerSettings = field(default_factory=SchedulerSettings)
    # Requests' class: header X-Sallama-Priority, else these rules, else the
    # model's own priority, else default_priority.
    priority_rules: list[Rule] = field(default_factory=list)
    default_priority: str = "interactive"
    # Chat models whose files are bigger than this use both GPUs unless they
    # set a device themselves (16 GB cards, minus room for KV cache).
    single_gpu_max_bytes: int = 13 * 10**9
    big_model_device: str = "CUDA0,CUDA1"
    # Set in the file by hand (keep_alive and scheduler keys): the nightly
    # tuner (tuner.py) leaves them alone.
    by_hand: set[str] = field(default_factory=set)
    # Values the tuner found, used with ``self_tune: apply``, and the ones
    # they stand in for.
    tuned: dict[str, float] = field(default_factory=dict)
    _untuned: dict[str, float] = field(default_factory=dict)

    def knob(self, name: str) -> float:
        return self.keep_alive if name == "keep_alive" else getattr(self.scheduler, name)

    def _set_knob(self, name: str, value: float) -> None:
        setattr(self if name == "keep_alive" else self.scheduler, name, value)

    def use_tuned(self, fresh: bool = False) -> None:
        """Put the tuner's values in place, or take them out when they no
        longer apply. ``fresh``: the settings were just read from the file."""
        if not fresh:
            for name, value in self._untuned.items():
                self._set_knob(name, value)
        self._untuned = {}
        if self.scheduler.self_tune == "apply":
            for name, value in self.tuned.items():
                if name not in self.by_hand:
                    self._untuned[name] = self.knob(name)
                    self._set_knob(name, value)

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    def model_settings(self, name: str, kind: str) -> ModelSettings:
        """Effective settings: per-model values over the defaults for its kind."""
        if kind == "embedding":
            base = self.embedding_defaults
        elif kind in SPEECH_KINDS:
            base = self.speech_defaults
        else:
            base = self.completion_defaults
        own = self.models.get(name) or ModelSettings()
        keep = own.keep_alive if own.keep_alive is not None else base.keep_alive
        return ModelSettings(
            device=own.device or base.device,
            ctx_size=own.ctx_size or base.ctx_size,
            parallel=own.parallel or base.parallel,
            extra_args=[*base.extra_args, *own.extra_args],
            keep_alive=keep if keep is not None else self.keep_alive,
            draft=own.draft if own.draft is not None else base.draft,
            pin=bool(own.pin if own.pin is not None else base.pin),
            priority=own.priority or base.priority,
            on_congestion=own.on_congestion or base.on_congestion,
            substitutes=own.substitutes if own.substitutes is not None else base.substitutes,
            cpu_fallback=own.cpu_fallback if own.cpu_fallback is not None else base.cpu_fallback,
            offload=own.offload if own.offload is not None else base.offload,
            ctx_max=own.ctx_max or base.ctx_max,
        )

    def apply(self, other: "Settings") -> list[str]:
        """Take the reloadable fields from ``other``; name the rest that differ
        (they need a server restart). Command-line overrides stay."""
        for name, value in self.cli_overrides.items():
            setattr(other, name, value)
        for name in ("keep_alive", "registry", "embedding_defaults", "completion_defaults", "speech_defaults",
                     "speech", "modules", "watch", "models", "engine",
                     "single_gpu_max_bytes", "big_model_device", "scheduler", "priority_rules",
                     "default_priority", "by_hand"):
            setattr(self, name, getattr(other, name))
        self.use_tuned(fresh=True)
        return [
            name for name in ("home", "host", "port", "admin_socket")
            if getattr(self, name) != getattr(other, name)
        ]


def _model_settings(raw: dict | None) -> ModelSettings:
    raw = raw or {}
    return ModelSettings(
        device=raw.get("device"),
        ctx_size=raw.get("ctx_size"),
        parallel=raw.get("parallel"),
        extra_args=[str(a) for a in raw.get("extra_args") or []],
        keep_alive=parse_keep_alive(raw["keep_alive"], 0) if raw.get("keep_alive") is not None else None,
        draft=bool(raw["draft"]) if raw.get("draft") is not None else None,
        pin=bool(raw["pin"]) if raw.get("pin") is not None else None,
        priority=check_priority(raw["priority"]) if raw.get("priority") else None,
        on_congestion=parse_ladder(raw["on_congestion"]) if raw.get("on_congestion") else None,
        substitutes=parse_substitutes(raw["substitutes"]) if raw.get("substitutes") is not None else None,
        cpu_fallback=parse_bool(raw["cpu_fallback"]) if raw.get("cpu_fallback") is not None else None,
        offload=parse_offload(raw["offload"]) if raw.get("offload") is not None else None,
        ctx_max=parse_ctx(raw["ctx_max"]) if raw.get("ctx_max") is not None else None,
    )


def parse_ctx(value) -> int:
    """Tokens: 131072 or "128k"."""
    text = str(value).strip().lower()
    try:
        n = int(text.removesuffix("k")) * (1024 if text.endswith("k") else 1)
    except ValueError:
        raise ValueError(f"expected a number of tokens (e.g. 128k), not {value!r}") from None
    if n < 512:
        raise ValueError(f"context out of range: {n}")
    return n


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("on", "true", "yes", "1"):
        return True
    if text in ("off", "false", "no", "0"):
        return False
    raise ValueError(f"expected on or off, not {value!r}")


def _scheduler_settings(raw: dict | None) -> SchedulerSettings:
    raw = raw or {}
    s = SchedulerSettings()
    for key in ("min_residency", "cooldown", "load_wait", "substitute_after", "breaker_window", "breaker_cooldown",
                "offload_protect"):
        if raw.get(key) is not None:
            setattr(s, key, parse_keep_alive(raw[key], getattr(s, key)))
    for key in ("parking", "move_to_fit", "affinity", "safety_adaptive"):
        if raw.get(key) is not None:
            setattr(s, key, parse_bool(raw[key]))
    if raw.get("on_congestion") is not None:
        s.on_congestion = parse_ladder(raw["on_congestion"])
    if raw.get("cpu_kinds") is not None:
        s.cpu_kinds = parse_kinds(raw["cpu_kinds"])
    for key in ("auto_demote", "self_tune"):
        if raw.get(key) is not None:
            mode = "off" if raw[key] is False else str(raw[key]).lower()
            if mode not in DEMOTE_MODES:
                raise ValueError(f"{key} must be one of: {', '.join(DEMOTE_MODES)}")
            setattr(s, key, mode)
    if raw.get("substitute_report"):
        if str(raw["substitute_report"]).lower() not in SUBSTITUTE_REPORTS:
            raise ValueError(f"substitute_report must be one of: {', '.join(SUBSTITUTE_REPORTS)}")
        s.substitute_report = str(raw["substitute_report"]).lower()
    for key in ("park_min_tokens", "congestion_log_days", "request_log_days", "slots_max", "breaker_threshold",
                "auto_demote_threshold"):
        if raw.get(key) is not None:
            setattr(s, key, int(raw[key]))
    for key in ("park_ram", "page_cache", "ram_reserve", "safety_max", "cpu_max", "offload_max_ram"):
        if raw.get(f"{key}_gb") is not None:
            setattr(s, f"{key}_bytes", int(float(raw[f"{key}_gb"]) * 10**9))
    if raw.get("offload") is not None:
        s.offload = parse_offload_mode(raw["offload"])
    if raw.get("ctx_max") is not None:
        s.ctx_max = parse_ctx(raw["ctx_max"])
    if raw.get("park_dir"):
        s.park_dir = Path(raw["park_dir"]).expanduser()
    return s


def load_settings(path: str | Path | None = None) -> Settings:
    """``path``, else $SALLAMA_CONFIG, else ~/.config/sallama/config.yaml
    (which need not exist: edits create it)."""
    path = Path(path or env("CONFIG") or default_config_path()).expanduser()
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    s = Settings()
    s.config_path = path
    if "home" in raw:
        s.home = Path(raw["home"]).expanduser()
    s.host = raw.get("host", s.host)
    s.port = int(raw.get("port", s.port))
    s.registry = raw.get("registry", s.registry).rstrip("/")
    s.keep_alive = parse_keep_alive(raw.get("keep_alive"), s.keep_alive)
    if raw.get("admin_socket"):
        s.admin_socket = Path(raw["admin_socket"]).expanduser()
    if env("HOME"):
        s.home = Path(env("HOME")).expanduser()
    elif raw.get("home"):
        s.home = Path(raw["home"]).expanduser()
    root = default_root(s.home)
    s.engine.llama_server = str(root / "llama-server")
    s.engine.env = engine_env(root)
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
    if "speech_defaults" in raw:
        s.speech_defaults = _model_settings(raw["speech_defaults"])
    sp = raw.get("speech") or {}
    if sp.get("python"):
        s.speech.python = str(Path(sp["python"]).expanduser())
    if sp.get("env"):
        s.speech.env = {str(k): str(v) for k, v in sp["env"].items()}
    if sp.get("defaults"):
        s.speech.defaults = {str(k): str(v) for k, v in sp["defaults"].items()}
    for key in ("cpu_fallback", "client_device"):
        if key in sp:
            setattr(s.speech, key, bool(sp[key]))
    if sp.get("accept_licenses"):
        s.speech.accept_licenses = [str(x) for x in sp["accept_licenses"]]
    s.modules.accept_licenses = [str(x) for x in (raw.get("modules") or {}).get("accept_licenses") or []]
    s.watch = parse_watch(raw.get("watch"))
    split = sp.get("split") or {}
    for key in ("min_seconds", "chunk_seconds"):
        if key in split:
            setattr(s.speech.split, key, float(split[key]))
    if "max_replicas" in split:
        s.speech.split.max_replicas = max(1, int(split["max_replicas"]))
    if "use_cpu" in split:
        s.speech.split.use_cpu = bool(split["use_cpu"])
    s.models = {name: _model_settings(m) for name, m in (raw.get("models") or {}).items()}
    s.scheduler = _scheduler_settings(raw.get("scheduler"))
    s.by_hand = {k for k, v in (raw.get("scheduler") or {}).items() if v is not None}
    if raw.get("keep_alive") is not None:
        s.by_hand.add("keep_alive")
    s.priority_rules = [Rule.parse(r) for r in raw.get("priority_rules") or []]
    if raw.get("default_priority"):
        s.default_priority = check_priority(raw["default_priority"])
    if raw.get("single_gpu_max_gb") is not None:
        s.single_gpu_max_bytes = int(float(raw["single_gpu_max_gb"]) * 10**9)
    if raw.get("big_model_device"):
        s.big_model_device = str(raw["big_model_device"])

    if env("HOME"):
        s.home = Path(env("HOME")).expanduser()
    if env("HOST"):
        s.host = env("HOST")
    if env("PORT"):
        s.port = int(env("PORT"))
    return s
