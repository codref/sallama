"""Engine modules (M7): model families that llama-server cannot run.

A module is a pinned Python package in an environment of its own, under
``<home>/modules/<name>``, whose server sallama starts, places, measures and
unloads like a llama-server. ``sallama module install neutrino`` creates the
environment; ``sallama pull neutrino-2`` fetches the weights into the store.

A module's model is a manifest like any other. Its config layer
(``MT_MODULE_CONFIG``) says which module runs it; the weights and the draft
model are ordinary model and draft layers, so size, ``rm``, page-cache warming
and the like need nothing special. The files are not GGUF: ``metadata``
answers in their place.

To add a family: an entry in ``CATALOG`` and an engine class (neutrino.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx

from .engine import EngineError, ModelSpec
from .fsutil import clone_or_copy
from .names import ModelName
from .store import MT_DRAFT, MT_MANIFEST, MT_MODEL, Model, ModelNotFound, Store

MT_MODULE_CONFIG = "application/vnd.sallm.module.config.v1+json"
MIB = 2**20

CATALOG: dict[str, dict] = {
    "neutrino": {
        "about": "Fermion Research's Neutrino models (NVIDIA GPU, text only)",
        # Closed, compiled GPU engine that changes often: a tested version,
        # upgraded by hand here. ``before`` pins what it depends on.
        "package": "fermion-research", "version": "0.3.28", "before": "2026-12-25",
        "license": "Fermion Community License 1.1 (free for personal use, research and small organisations, "
                   "which register commercial use first; not for training other models)",
    },
}

# Models by repository name (any tag). Sizes and SHA-256 pin the files.
MODELS: dict[str, dict] = {
    "neutrino-2": {
        "module": "neutrino", "about": "Neutrino-2, 131k context, tools, thinking",
        "context_length": 131072, "parameters": "", "quantization": "Fermion",
        # GPU memory before the first measurement: base + per token of context
        # (measured: 8608 MiB at 32k, 9568 at 131k).
        "vram_base": 8300 * MIB, "vram_per_token": 10240,
        # What long prompts add to that later, per token of context (9.2 GiB
        # after a load at 131k, 10.6 after prompts of 73k and 122k tokens).
        "vram_growth": 11500,
        "files": [
            {"media": MT_MODEL, "repo": "FermionResearch/Neutrino-2", "name": "neutrino-2-server.weights", "size": 4795427584,
             "sha256": "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"},
            {"media": MT_DRAFT, "repo": "FermionResearch/Neutrino-2-Draft", "name": "neutrino-2-draft-server.weights", "size": 136455910,
             "sha256": "944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718"},
        ],
    },
}


# ── environments ─────────────────────────────────────────────────────────────

def module_dir(home: Path, name: str) -> Path:
    return Path(home) / "modules" / name


def python(home: Path, name: str) -> Path:
    return module_dir(home, name) / "venv" / "bin" / "python"


def installed_version(home: Path, name: str) -> str | None:
    try:
        version = (module_dir(home, name) / "VERSION").read_text().strip()
    except OSError:
        return None
    return version if version and python(home, name).exists() else None


def license_accepted(name: str, accepted: list[str]) -> bool:
    return name in accepted


def check_license(name: str, accepted: list[str]) -> None:
    entry = CATALOG[name]
    if entry.get("license") and not license_accepted(name, accepted):
        raise EngineError(f"{name} is under the {entry['license']}; to install and use it, add it to the config:\n"
                          f"modules:\n  accept_licenses: [{name}]")


def _entry(name: str) -> dict:
    if name not in CATALOG:
        raise EngineError(f"unknown module '{name}' (known: {', '.join(CATALOG)})")
    return CATALOG[name]


def install(home: Path, name: str, accepted: list[str], *, run: Callable = subprocess.run) -> str:
    """Create the module's environment with its pinned package. An
    environment that fails to install leaves the one in use alone."""
    entry = _entry(name)
    check_license(name, accepted)
    root = module_dir(home, name)
    root.mkdir(parents=True, exist_ok=True)
    # An environment holds its own path, so it is built where it stays, and
    # ``venv`` links to the one in use.
    new, venv = root / f"venv-{entry['version']}", root / "venv"
    if not (venv.is_symlink() and venv.resolve() == new.resolve()):
        shutil.rmtree(new, ignore_errors=True)  # left by an install that failed
    requirement = f"{entry['package']}=={entry['version']}"
    uv = shutil.which("uv")
    if uv:
        steps = [[uv, "venv", "--allow-existing", "--python", sys.executable, str(new)],
                 [uv, "pip", "install", "--python", str(new / "bin" / "python"),
                  "--exclude-newer", entry["before"], requirement]]
    else:
        steps = [[sys.executable, "-m", "venv", str(new)],
                 [str(new / "bin" / "python"), "-m", "pip", "install", requirement]]
    for argv in steps:
        done = run(argv)
        if done.returncode != 0:
            raise EngineError(f"installing {requirement} failed ({' '.join(argv[:3])} …: exit code {done.returncode})")
    previous = venv.resolve() if venv.is_symlink() else None
    link = root / "venv.new"
    link.unlink(missing_ok=True)
    link.symlink_to(new.name)
    os.replace(link, venv)
    (root / "VERSION").write_text(entry["version"] + "\n")
    if previous is not None and previous != new.resolve() and previous.parent == root.resolve():
        shutil.rmtree(previous, ignore_errors=True)
    return entry["version"]


def models_of(store: Store, name: str) -> list[Model]:
    return [m for m in store.list() if is_module(m) and config(store, m).get("module") == name]


def remove(home: Path, store: Store, name: str) -> None:
    _entry(name)
    users = [m.name.display for m in models_of(store, name)]
    if users:
        raise EngineError(f"{name} runs {', '.join(users)}: remove that first (sallama rm {users[0]})")
    root = module_dir(home, name)
    if not root.exists():
        raise EngineError(f"module '{name}' is not installed")
    shutil.rmtree(root)


# ── store ────────────────────────────────────────────────────────────────────

def is_module(model: Model) -> bool:
    return model.config.media_type == MT_MODULE_CONFIG


def config(store: Store, model: Model) -> dict:
    return store.config(model) if is_module(model) else {}


def catalog_entry(raw_name: str) -> tuple[ModelName, dict] | None:
    try:
        name = ModelName.parse(raw_name)
    except ValueError:
        return None
    if name.host != "registry.ollama.ai" or name.namespace != "library" or name.repo not in MODELS:
        return None
    return name, MODELS[name.repo]


def metadata(store: Store, model: Model) -> dict:
    """What the GGUF header would say, for code that asks for the
    architecture, the trained context, or what the chat template takes."""
    cfg = config(store, model)
    arch = str(cfg.get("model_family") or cfg.get("module") or "module")
    return {"general.architecture": arch, f"{arch}.context_length": int(cfg.get("context_length") or 0),
            "tokenizer.chat_template": " ".join(cfg.get("template_features") or [])}


def spec_for(store: Store, model: Model, ms, own) -> ModelSpec:
    """``ms``: its effective settings; ``own``: those set for this very model.

    One request at a time and the full context by default: a second
    conversation slot turns the prompt cache off, and the long context costs
    under 1 GB more (M7 phase 0)."""
    cfg = config(store, model)
    trained = int(cfg.get("context_length") or 0) or 4096
    wanted = own.ctx_size if own and own.ctx_size else trained
    device = ms.device if ms.device not in ("", "auto", None) else "CUDA0"
    return ModelSpec(
        name=model.name.display, kind="completion", weights=store.weights_path(model),
        ctx_size=min(wanted, trained), parallel=1, device=device.split(",")[0].strip(),
        draft=store.draft_path(model) if ms.draft is not False else None,
        extra_args=list(own.extra_args) if own else [], backend=cfg["module"], source=cfg["model"],
    )


def vram_guess(store: Store, model: Model, ctx: int) -> int:
    entry = MODELS.get(str(config(store, model).get("model")), {})
    return int(entry.get("vram_base") or model.size) + ctx * int(entry.get("vram_per_token") or 0)


def vram_growth(store: Store, model: Model, ctx: int) -> int:
    """GPU memory it may still take after loading: kept free for it."""
    return ctx * int(MODELS.get(str(config(store, model).get("model")), {}).get("vram_growth") or 0)


def engine_for(spec: ModelSpec, settings):
    from .neutrino import NeutrinoServer

    return {"neutrino": NeutrinoServer}[spec.backend](spec, settings, settings.logs_dir)


# ── pull ─────────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_manifest(store: Store, name: ModelName, model: str) -> Model:
    entry = MODELS[model]
    cfg = {"model_format": "module", "model_family": entry["module"], "module": entry["module"], "model": model,
           "model_type": entry["parameters"], "file_type": entry["quantization"],
           "context_length": entry["context_length"], "template_features": ["tools", "enable_thinking"]}
    data = json.dumps(cfg, sort_keys=True).encode()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    blob = store.blob_path(digest)
    blob.parent.mkdir(parents=True, exist_ok=True)
    tmp = blob.with_name(blob.name + "-partial")
    tmp.write_bytes(data)
    os.replace(tmp, blob)
    layers = [{"mediaType": f["media"], "digest": "sha256:" + f["sha256"], "size": f["size"]} for f in entry["files"]]
    store.write_manifest(name, json.dumps({
        "schemaVersion": 2, "mediaType": MT_MANIFEST,
        "config": {"mediaType": MT_MODULE_CONFIG, "digest": digest, "size": len(data)}, "layers": layers,
    }, indent=1).encode())
    return store.get(name)


async def pull(store: Store, raw_name: str, *, home: Path, accepted: list[str],
               client: httpx.AsyncClient | None = None, local: list[Path] | None = None) -> AsyncIterator[dict]:
    """Ollama-style progress for a module's model. Files already downloaded
    by the vendor's own tool (``local`` folders) are shared, not fetched."""
    found = catalog_entry(raw_name)
    if found is None:
        raise ModelNotFound(f"'{raw_name}' is not a module's model ({', '.join(MODELS)})")
    name, entry = found
    check_license(entry["module"], accepted)
    if installed_version(home, entry["module"]) is None:
        raise EngineError(f"{name.display} needs a module: sallama module install {entry['module']}")
    local = [Path.home() / ".fermion" / "models"] if local is None else local
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0), follow_redirects=True)
    try:
        for f in entry["files"]:
            digest, size = "sha256:" + f["sha256"], f["size"]
            status = f"pulling {f['name']}"
            blob = store.blob_path(digest)
            if not store.has_blob(digest, size):
                blob.parent.mkdir(parents=True, exist_ok=True)
                tmp = blob.with_name(blob.name + "-partial")
                source = next((d / f["name"] for d in local
                               if (d / f["name"]).is_file() and (d / f["name"]).stat().st_size == size), None)
                if source is not None:
                    yield {"status": f"copying {source}"}
                    await asyncio.to_thread(clone_or_copy, source, tmp)
                    if await asyncio.to_thread(_sha256, tmp) != f["sha256"]:
                        source = None  # another version of the file: download ours
                if source is None:
                    async for done in _download(client, f, tmp):
                        yield {"status": status, "digest": digest, "total": size, "completed": done}
                    yield {"status": f"verifying {f['name']}"}
                    if await asyncio.to_thread(_sha256, tmp) != f["sha256"]:
                        tmp.unlink(missing_ok=True)
                        raise EngineError(f"{f['name']}: SHA-256 does not match the tested version (it may have been "
                                          f"replaced by a newer one, which this sallama does not know)")
                os.replace(tmp, blob)
            yield {"status": status, "digest": digest, "total": size, "completed": size}
    finally:
        if own:
            await client.aclose()
    yield {"status": "writing manifest"}
    write_manifest(store, name, name.repo)
    yield {"status": "success"}


async def _download(client: httpx.AsyncClient, f: dict, tmp: Path) -> AsyncIterator[int]:
    """Into ``tmp``, going on from what an interrupted download left."""
    have = tmp.stat().st_size if tmp.exists() else 0
    if have >= f["size"]:
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    async with client.stream("GET", f"https://huggingface.co/{f['repo']}/resolve/main/{f['name']}",
                             headers=headers) as resp:
        if resp.status_code >= 400:
            raise EngineError(f"downloading {f['name']} failed: HTTP {resp.status_code}")
        if resp.status_code != 206:
            have = 0
        with open(tmp, "ab" if have else "wb") as out:
            step = have
            async for chunk in resp.aiter_bytes(1 << 20):
                out.write(chunk)
                have += len(chunk)
                if have - step >= 32 * MIB:
                    step = have
                    yield have
