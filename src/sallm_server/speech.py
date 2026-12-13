"""Speech models: speech-to-text, text-to-speech, diarization, voiceprints (M4).

A speech model is a manifest in the store like any other, under a family
namespace (``stt/parakeet-tdt-0.6b-v3``, ``tts/kokoro``), whose config layer
says which worker runs it and which Hugging Face model it loads. Its files
live in the Hugging Face cache, not in our blobs. ``pull`` of a catalog name
writes the manifest and fills the cache (PLAN.md §6, "speech manifests").

Each loaded speech model is one worker process (``speech_worker.py``) run
with the Python of the environment that has the speech libraries; the
scheduler places, measures and evicts it like a llama-server.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from .engine import EngineError, LlamaServer, ModelSpec, OutOfMemory, UpstreamError, _error_message, device_env
from .names import ModelName
from .store import MT_MANIFEST, Model, ModelNotFound, Store

MT_SPEECH_CONFIG = "application/vnd.sallm.speech.config.v1+json"
FAMILIES = ("stt", "tts", "diarize", "voiceprint")
GB = 10**9

# name -> worker family, backend, Hugging Face model, GPU memory before the
# first measurement (bytes; the scheduler records the real use at load).
CATALOG: dict[str, dict] = {
    "stt/parakeet-tdt-0.6b-v3": {"family": "stt", "backend": "nemo", "model": "nvidia/parakeet-tdt-0.6b-v3",
                                 "vram": int(3.0 * GB), "about": "NVIDIA Parakeet TDT 0.6B v3, 25 languages"},
    "stt/whisper-large-v3": {"family": "stt", "backend": "whisper", "model": "large-v3",
                             "vram": int(4.5 * GB), "about": "faster-whisper large-v3"},
    "stt/whisper-medium": {"family": "stt", "backend": "whisper", "model": "medium",
                           "vram": int(2.5 * GB), "about": "faster-whisper medium"},
    # Voice commands (pawn's edge ASR): prompt, language picked among a set.
    **{f"stt/faster-whisper-{size}": {"family": "stt", "backend": "fwcommand", "model": size, "vram": vram,
                                       "about": f"faster-whisper {size} for short commands (prompt, languages)"}
       for size, vram in (("tiny", int(0.6 * GB)), ("base", int(0.7 * GB)), ("small", int(1.0 * GB)),
                          ("medium", int(1.8 * GB)))},
    "tts/kokoro": {"family": "tts", "backend": "kokoro", "model": "hexgrad/Kokoro-82M",
                   "vram": int(1.5 * GB), "about": "Kokoro 82M; OpenAI voice names or Kokoro ids"},
    "tts/xtts-v2": {"family": "tts", "backend": "xtts", "model": "tts_models/multilingual/multi-dataset/xtts_v2",
                    "vram": int(3.0 * GB), "license": "Coqui Public Model License (non-commercial)",
                    "about": "Coqui XTTS-v2, 17 languages, cloned voices (/v1/audio/voices)"},
    "diarize/nemotron-3": {"family": "diarize", "backend": "nemotron", "model": "nvidia/Nemotron-3-Diarization",
                           "vram": int(1.5 * GB), "about": "Sortformer / Nemotron-3, up to 8 speakers"},
    "diarize/sortformer-4spk": {"family": "diarize", "backend": "nemotron", "model": "nvidia/diar_sortformer_4spk-v1",
                                "vram": int(1.5 * GB), "about": "Sortformer, up to 4 speakers"},
    "diarize/pyannote-community-1": {"family": "diarize", "backend": "pyannote",
                                     "model": "pyannote/speaker-diarization-community-1",
                                     "vram": int(2.0 * GB), "about": "pyannote community-1 (gated: needs HF_TOKEN)"},
    "voiceprint/titanet-large": {"family": "voiceprint", "backend": "titanet",
                                 "model": "nvidia/speakerverification_en_titanet_large",
                                 "vram": int(0.8 * GB), "about": "NVIDIA TitaNet-Large speaker embeddings"},
}

# OpenAI model names clients send; they go to the configured (or first
# installed) model of the family.
OPENAI_ALIASES = {
    "whisper-1": "stt", "gpt-4o-transcribe": "stt", "gpt-4o-mini-transcribe": "stt",
    "tts-1": "tts", "tts-1-hd": "tts", "gpt-4o-mini-tts": "tts",
}


def catalog_entry(raw_name: str) -> tuple[ModelName, dict] | None:
    try:
        name = ModelName.parse(raw_name)
    except ValueError:
        return None
    key = f"{name.namespace}/{name.repo}"
    if name.host != "registry.ollama.ai" or key not in CATALOG:
        return None
    return name, CATALOG[key]


# ── store ────────────────────────────────────────────────────────────────────

def is_speech(model: Model) -> bool:
    return model.config.media_type == MT_SPEECH_CONFIG


def config(store: Store, model: Model) -> dict:
    return store.config(model) if is_speech(model) else {}


def family(store: Store, model: Model) -> str:
    return str(config(store, model).get("family") or "")


def write_manifest(store: Store, name: ModelName, entry: dict) -> Model:
    """A manifest with only a config layer: the weights are in the HF cache."""
    cfg = {
        "model_format": "speech", "model_family": entry["family"], "family": entry["family"],
        "backend": entry["backend"], "model": entry["model"], "vram": int(entry.get("vram") or GB),
    }
    data = json.dumps(cfg, sort_keys=True).encode()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    blob = store.blob_path(digest)
    blob.parent.mkdir(parents=True, exist_ok=True)
    if not blob.exists():
        tmp = blob.with_name(blob.name + "-partial")
        tmp.write_bytes(data)
        os.replace(tmp, blob)
    manifest = {"schemaVersion": 2, "mediaType": MT_MANIFEST,
                "config": {"mediaType": MT_SPEECH_CONFIG, "digest": digest, "size": len(data)}, "layers": []}
    store.write_manifest(name, json.dumps(manifest, indent=1).encode())
    return store.get(name)


def installed(store: Store, fam: str | None = None) -> list[Model]:
    return [m for m in store.list() if is_speech(m) and (fam is None or family(store, m) == fam)]


def _preference(store: Store, model: Model) -> tuple:
    """General models before command ones (``fwcommand`` returns no
    timestamps), then catalog order (parakeet first), then name."""
    names = list(CATALOG)
    base = f"{model.name.namespace}/{model.name.repo}"
    return (config(store, model).get("backend") == "fwcommand",
            names.index(base) if base in names else len(names), model.name.display)


def resolve(store: Store, raw_name: str, fam: str, defaults: dict[str, str] | None = None) -> Model:
    """The speech model a request names: a store name, the Hugging Face id it
    loads (what parakeet is configured with), or an OpenAI name."""
    defaults = defaults or {}
    raw = (raw_name or "").strip()
    if raw:
        try:
            model = store.get(raw)
            if family(store, model) == fam:
                return model
        except (ModelNotFound, ValueError):
            pass
        for model in sorted(installed(store, fam), key=lambda m: _preference(store, m)):
            cfg = config(store, model)
            if raw in (cfg.get("model"), model.name.repo, f"{model.name.namespace}/{model.name.repo}"):
                return model
    if not raw or raw in OPENAI_ALIASES or raw == fam:
        if defaults.get(fam):
            return store.get(defaults[fam])
        models = installed(store, fam)
        if models:
            return min(models, key=lambda m: _preference(store, m))
        raise ModelNotFound(f"no {fam} model installed (e.g. sallm-server pull {_example(fam)})")
    raise ModelNotFound(f"{fam} model '{raw}' not found (installed: "
                        f"{', '.join(m.name.display for m in installed(store, fam)) or 'none'})")


def _example(fam: str) -> str:
    return next(name for name, e in CATALOG.items() if e["family"] == fam)


# ── pull ─────────────────────────────────────────────────────────────────────

def default_python() -> str:
    """The speech environment: parakeet's, if it is where it is on this box."""
    candidate = Path.home() / "projects" / "parakeet" / ".venv" / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable


WORKER = Path(__file__).with_name("speech_worker.py")


def worker_argv(python: str, cfg: dict, *extra: str) -> list[str]:
    # -P: do not put this folder first on sys.path (our config.py, stats.py
    # etc. would shadow modules of the speech environment).
    return [python, "-P", str(WORKER), "--family", cfg["family"], "--backend", cfg["backend"],
            "--model", cfg["model"], *extra]


def license_accepted(name: str, accepted: list[str]) -> bool:
    """``tts/xtts-v2`` (any tag) is in ``speech.accept_licenses``."""
    base = name.split(":", 1)[0]
    return any(a.split(":", 1)[0] == base for a in accepted)


async def pull(store: Store, raw_name: str, *, python: str, env: dict[str, str],
               accepted: list[str] | None = None) -> AsyncIterator[dict]:
    """Ollama-style progress for a catalog speech model."""
    found = catalog_entry(raw_name)
    if found is None:
        raise ModelNotFound(f"'{raw_name}' is not a known speech model ({', '.join(CATALOG)})")
    name, entry = found
    extra: list[str] = []
    if entry.get("license"):
        if not license_accepted(name.display, accepted or []):
            raise EngineError(f"{name.display} is under the {entry['license']}; add it to "
                              f"speech.accept_licenses in the config to pull and use it")
        extra.append("--accept-license")
    yield {"status": f"pulling {entry['model']} into the Hugging Face cache"}
    proc = await asyncio.create_subprocess_exec(
        *worker_argv(python, entry, "--download", *extra), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, env={**os.environ, **env},
    )
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        tail = out.decode(errors="replace").strip().splitlines()[-3:]
        raise EngineError(f"downloading {entry['model']} failed: {' | '.join(tail)}")
    yield {"status": "writing manifest"}
    write_manifest(store, name, entry)
    yield {"status": "success"}


# ── worker engine ────────────────────────────────────────────────────────────

class SpeechWorker(LlamaServer):
    """Same lifecycle as a llama-server (start, health, stop, log), another program."""

    def __init__(self, spec: ModelSpec, settings, log_dir: Path):
        super().__init__(spec, settings.engine, log_dir)
        self.speech = settings.speech
        self.voices_dir = voices_dir(settings)
        self.last_work: tuple[float, int | None] = (0.0, None)  # (audio seconds, GPU work bytes)

    def argv(self, port: int) -> list[str]:
        cfg = {"family": self.spec.kind, "backend": self.spec.backend, "model": str(self.spec.source)}
        device = "cpu" if (self.spec.device or "").lower() == "cpu" else "cuda"
        extra = ["--voices-dir", str(self.voices_dir)] if self.spec.backend == "xtts" else []
        if license_accepted(self.spec.name, self.speech.accept_licenses):
            extra.append("--accept-license")
        return worker_argv(self.speech.python, cfg, "--port", str(port), "--device", device, *extra)

    def env(self) -> dict[str, str]:
        dev = self.spec.device if (self.spec.device or "").lower() != "cpu" else None
        extra = device_env(dev)[0]
        if (self.spec.device or "").lower() == "cpu":
            extra["CUDA_VISIBLE_DEVICES"] = ""
        return {**os.environ, **self.speech.env, **extra}

    def load_failed(self, code: int | None, log_tail: str) -> EngineError:
        lines = [l for l in log_tail.strip().splitlines() if l.strip()]
        detail = " | ".join(lines[-3:]) or "no log"
        text = log_tail.lower()
        if "out of memory" in text or code == 3:
            return OutOfMemory(f"{self.spec.name} does not fit in free GPU memory ({detail[-400:]})")
        return EngineError(f"speech worker for {self.spec.name} exited (code {code}): {detail[-600:]}")

    async def call(self, path: str, *, content: bytes | None = None, json_body: dict | None = None,
                   params: dict | None = None, timeout: float = 3600.0) -> httpx.Response:
        resp = await self._client.post(path, content=content, json=json_body, params=params or {},
                                       timeout=timeout)
        try:
            work = resp.headers.get("X-Work-Bytes")
            self.last_work = (float(resp.headers.get("X-Audio-Seconds") or 0.0), int(work) if work else None)
        except ValueError:
            self.last_work = (0.0, None)
        if resp.status_code >= 400:
            message = _error_message(resp.text)
            if resp.status_code == 507:
                raise OutOfMemory(f"{self.spec.name}: {message}")
            raise UpstreamError(resp.status_code, message)
        return resp


def voices_dir(settings) -> Path:
    """Cloned XTTS voices: one folder of WAV samples per voice."""
    return Path(settings.home) / "voices"


def normalize_device(value: str | None) -> str:
    """A client's or config's device -> "auto", "cpu", "gpu" or "CUDA<n>"."""
    v = (value or "").strip().lower().replace(" ", "")
    if v in ("", "auto", "default"):
        return "auto"
    if v == "cpu":
        return "cpu"
    if v in ("gpu", "cuda"):
        return "gpu"
    for prefix in ("cuda:", "cuda", "gpu:", "gpu"):
        if v.startswith(prefix) and v[len(prefix):].isdigit():
            return f"CUDA{int(v[len(prefix):])}"
    if "," in v:
        return "gpu"  # a device list means "on the GPUs"; a worker uses one
    raise ValueError(f"unknown device {value!r}: use auto, cpu, gpu, CUDA0 or CUDA1")


def spec_for(store: Store, model: Model, ms) -> ModelSpec:
    cfg = config(store, model)
    device = ms.device if ms.device not in ("", "auto") else None
    return ModelSpec(
        name=model.name.display, kind=cfg["family"], weights=Path(cfg["model"]), ctx_size=0, parallel=1,
        device=device, backend=cfg["backend"], source=cfg["model"],
    )


def vram_guess(store: Store, model: Model) -> int:
    return int(config(store, model).get("vram") or GB)
