"""Import models from an existing Ollama store, without downloading them again.

Ollama's store (``/usr/share/ollama/.ollama/models``) has the same layout as
ours, but belongs to the ``ollama`` user (mode 700), so this runs as root:

    sudo ~/projects/sallm-server/.venv/bin/sallm-server import-ollama

Blobs are cloned (FICLONE): on btrfs (this box) the copy shares the blocks
instead of writing them again: no extra disk, and the copies stay
valid when Ollama's store is deleted. Copies are given to the invoking user.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .fsutil import clone_or_copy
from .names import ModelName
from .store import Store

OLLAMA_STORE = Path("/usr/share/ollama/.ollama/models")


@dataclass
class Found:
    name: ModelName
    manifest: bytes
    digests: list[tuple[str, int]] = field(default_factory=list)  # (digest, size)

    @property
    def size(self) -> int:
        return sum(size for _, size in self.digests)


def scan(source: Path) -> Iterator[Found]:
    """Every model in an Ollama store."""
    base = source / "manifests"
    for path in sorted(base.glob("*/*/*/*")):
        if not path.is_file():
            continue
        host, namespace, repo, tag = path.relative_to(base).parts
        data = path.read_bytes()
        try:
            manifest = json.loads(data)
        except json.JSONDecodeError:
            continue
        digests = [(manifest["config"]["digest"], int(manifest["config"].get("size", 0)))]
        digests += [(layer["digest"], int(layer.get("size", 0))) for layer in manifest.get("layers", [])]
        yield Found(ModelName(host, namespace, repo, tag), data, digests)


def _give(path: Path, owner: tuple[int, int] | None) -> None:
    if owner is not None:
        os.chown(path, *owner, follow_symlinks=False)


def _mkdirs(path: Path, stop: Path, owner: tuple[int, int] | None) -> None:
    """mkdir -p, giving every created directory to ``owner``."""
    missing = []
    while not path.exists() and path != stop:
        missing.append(path)
        path = path.parent
    for d in reversed(missing):
        d.mkdir()
        _give(d, owner)


def import_models(
    source: Path, store: Store, names: list[str] | None = None, *,
    owner: tuple[int, int] | None = None, dry_run: bool = False, force: bool = False,
) -> Iterator[tuple[str, str, int]]:
    """Yields (model, what happened, bytes copied)."""
    wanted = {ModelName.parse(n).display for n in names} if names else None
    have = {m.name.display for m in store.list()}
    if not dry_run:
        _mkdirs(store.root, store.root.parent, owner)
    for found in scan(source):
        name = found.name.display
        if wanted is not None and name not in wanted:
            continue
        if name in have and not force:
            yield name, "already in store", 0
            continue
        missing = []
        for digest, size in found.digests:
            src = source / "blobs" / digest.replace(":", "-")
            if not src.exists():
                break
            if not store.has_blob(digest, size or None):
                missing.append((digest, src))
        else:
            if dry_run:
                yield name, f"would import ({len(missing)} new files)", sum(s.stat().st_size for _, s in missing)
                continue
            copied = 0
            for digest, src in missing:
                dst = store.blob_path(digest)
                _mkdirs(dst.parent, store.root, owner)
                tmp = dst.with_name(dst.name + "-import")
                clone_or_copy(src, tmp)  # shared blocks on btrfs
                _give(tmp, owner)
                os.replace(tmp, dst)
                copied += dst.stat().st_size
            path = store.manifest_path(found.name)
            _mkdirs(path.parent, store.root, owner)
            store.write_manifest(found.name, found.manifest)
            _give(path, owner)
            yield name, "imported", copied
            continue
        yield name, "skipped: a file is missing in the Ollama store", 0
