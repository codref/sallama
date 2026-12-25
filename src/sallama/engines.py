"""Our own pinned copy of the llama-server engine.

Ollama ships a CUDA build of llama-server for these cards (sm_120) with
support for the models it serves (gemma4, qwen3.5/4, decision models).
Running it from Ollama's folder ties sallama to Ollama's install: an
upgrade changes the engine under us, an uninstall removes it. So we copy
what the engine needs (~1.2 GB) into ``<home>/engine/<version>`` and point
``<home>/engine/current`` at it. Upgrading is a new copy, rolling back is
moving the link.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from .fsutil import clone_or_copy

OLLAMA_LIB = Path("/usr/local/lib/ollama")
CUDA_DIR = "cuda_v13"  # sm_120 needs CUDA >= 12.8; 13 is what Ollama uses here


def engine_env(root: Path) -> dict[str, str]:
    """Environment that makes llama-server in ``root`` find its libraries and
    its CUDA backend (without GGML_BACKEND_PATH it sees no GPU)."""
    return {
        "LD_LIBRARY_PATH": f"{root / CUDA_DIR}:{root}",
        "GGML_BACKEND_PATH": str(root / CUDA_DIR / "libggml-cuda.so"),
    }


def engine_version(root: Path) -> str:
    """llama-server's version line, e.g. "1.1.0-dev (Ollama 0.40.21)"."""
    try:
        out = subprocess.run(
            [str(root / "llama-server"), "--version"], capture_output=True, text=True, timeout=30,
            env={**os.environ, **engine_env(root)},
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = (out.stdout + out.stderr).strip()
    m = re.search(r"version[:\s]+(\S+)", text, re.I)
    return m.group(1) if m else (text.splitlines() or ["unknown"])[0]


_libraries: dict[tuple, bytes] = {}


def knows(root: Path, architecture: str) -> bool:
    """Can this llama-server load a GGUF of ``architecture``? Its library
    names each one it was built with, as text or, when that is too short to be
    stored as text, as the class that builds it. True when it cannot be read."""
    path = root / "libllama.so"
    try:
        stamp = (str(path.resolve()), path.stat().st_mtime_ns)
        if stamp not in _libraries:
            data = path.read_bytes()
            _libraries.clear()
            # Only the names: the library is 40 MB.
            _libraries[stamp] = b"\0".join({*re.findall(rb"(?<=\0)[a-z][a-z0-9_.-]{1,40}(?=\0)", data),
                                            *re.findall(rb"\d+llama_model_[a-z0-9_]+", data)})
    except OSError:
        return True
    symbol = "llama_model_" + architecture.replace("-", "_").replace(".", "_")
    names = b"\0" + _libraries[stamp] + b"\0"
    return f"\0{architecture}\0".encode() in names or f"\0{len(symbol)}{symbol}".encode() in names


def _ollama_version() -> str:
    try:
        out = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = out.stdout + out.stderr
    # With the server stopped, the first version printed is not the client's.
    m = re.search(r"client version is (\d+\.\d+\.\d+)", text) or re.search(r"version is (\d+\.\d+\.\d+)", text)
    return m.group(1) if m else ""


def install(home: Path, source: Path = OLLAMA_LIB, name: str | None = None) -> Path:
    """Copy llama-server, its libraries and the CUDA backend into our home.

    Returns the new engine folder; ``engine/current`` points at it.
    """
    if not (source / "llama-server").exists():
        raise FileNotFoundError(f"no llama-server in {source}")
    name = name or f"ollama-{_ollama_version() or 'unknown'}"
    engines = home / "engine"
    target = engines / name
    tmp = engines / f".{name}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    def copy(src: Path, dst: Path) -> None:
        if src.is_symlink():
            dst.symlink_to(os.readlink(src))
        else:
            clone_or_copy(src, dst)  # shared blocks on btrfs

    copy(source / "llama-server", tmp / "llama-server")
    for lib in source.glob("lib*.so*"):  # ggml, llama, mtmd, CPU variants
        copy(lib, tmp / lib.name)
    shutil.copytree(source / CUDA_DIR, tmp / CUDA_DIR, symlinks=True, copy_function=lambda s, d: copy(Path(s), Path(d)))
    for notice in source.glob("*LICENSE*"):
        shutil.copy2(notice, tmp / notice.name)
    version = engine_version(tmp)
    if version == "unknown":
        shutil.rmtree(tmp)
        raise RuntimeError("the copied llama-server does not run")
    (tmp / "VERSION").write_text(f"{version}\ncopied from {source}\n")
    if target.exists():
        shutil.rmtree(target)
    tmp.rename(target)
    use(home, name)
    return target


def use(home: Path, name: str) -> Path:
    """Point ``engine/current`` at an installed engine."""
    target = home / "engine" / name
    if not (target / "llama-server").exists():
        raise FileNotFoundError(f"no engine {name!r} in {home / 'engine'}")
    link = home / "engine" / "current"
    tmp = link.with_name(".current.tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(name)
    os.replace(tmp, link)
    return target


def installed(home: Path) -> list[dict]:
    engines = home / "engine"
    current = (engines / "current").resolve() if (engines / "current").exists() else None
    out = []
    for d in sorted(engines.glob("*")) if engines.exists() else []:
        if d.name.startswith(".") or d.name == "current" or not (d / "llama-server").exists():
            continue
        version = (d / "VERSION").read_text().splitlines()[0] if (d / "VERSION").exists() else "?"
        out.append({"name": d.name, "version": version, "current": d.resolve() == current})
    return out


def default_root(home: Path) -> Path:
    """Our pinned copy if installed, else Ollama's folder."""
    current = home / "engine" / "current"
    return current if (current / "llama-server").exists() else OLLAMA_LIB
