"""Model store with Ollama's on-disk layout.

    <root>/manifests/<host>/<namespace>/<repo>/<tag>   JSON manifest
    <root>/blobs/sha256-<hex>                          content-addressed layers

Same layout as ``~/.ollama/models``, so an existing Ollama store can be used
as-is by pointing ``home`` at it (read access needed).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .names import ModelName

MT_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
MT_CONFIG = "application/vnd.docker.container.image.v1+json"
MT_MODEL = "application/vnd.ollama.image.model"
MT_PROJECTOR = "application/vnd.ollama.image.projector"
MT_DRAFT = "application/vnd.ollama.image.draft"
MT_TEMPLATE = "application/vnd.ollama.image.template"
MT_SYSTEM = "application/vnd.ollama.image.system"
MT_PARAMS = "application/vnd.ollama.image.params"
MT_LICENSE = "application/vnd.ollama.image.license"


class ModelNotFound(LookupError):
    pass


@dataclass
class Layer:
    media_type: str
    digest: str
    size: int


@dataclass
class Model:
    name: ModelName
    manifest_digest: str  # sha256:<hex> of the manifest file
    modified: datetime
    config: Layer
    layers: list[Layer] = field(default_factory=list)

    @property
    def id(self) -> str:
        """Short id as Ollama shows it."""
        return self.manifest_digest.split(":", 1)[1][:12]

    @property
    def size(self) -> int:
        return sum(layer.size for layer in self.layers)

    def layer(self, media_type: str) -> Layer | None:
        for layer in self.layers:
            if layer.media_type == media_type:
                return layer
        return None


def digest_path(root: Path, digest: str) -> Path:
    algo, _, hexdigest = digest.partition(":")
    if algo != "sha256" or len(hexdigest) != 64:
        raise ValueError(f"invalid digest {digest!r}")
    return root / "blobs" / f"sha256-{hexdigest}"


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ── paths ────────────────────────────────────────────────────────────
    def manifest_path(self, name: ModelName) -> Path:
        return self.root / "manifests" / name.host / name.namespace / name.repo / name.tag

    def blob_path(self, digest: str) -> Path:
        return digest_path(self.root, digest)

    # ── reading ──────────────────────────────────────────────────────────
    def get(self, raw_name: str | ModelName) -> Model:
        name = raw_name if isinstance(raw_name, ModelName) else ModelName.parse(raw_name)
        path = self.manifest_path(name)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise ModelNotFound(f"model '{name}' not found") from None
        manifest = json.loads(data)

        def layer(raw: dict) -> Layer:
            return Layer(raw["mediaType"], raw["digest"], int(raw.get("size", 0)))

        return Model(
            name=name,
            manifest_digest="sha256:" + hashlib.sha256(data).hexdigest(),
            modified=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
            config=layer(manifest["config"]),
            layers=[layer(raw) for raw in manifest.get("layers", [])],
        )

    def list(self) -> list[Model]:
        base = self.root / "manifests"
        if not base.is_dir():
            return []
        models = []
        for path in sorted(base.glob("*/*/*/*")):
            if not path.is_file():
                continue
            host, namespace, repo, tag = path.relative_to(base).parts
            try:
                models.append(self.get(ModelName(host, namespace, repo, tag)))
            except (ValueError, KeyError, json.JSONDecodeError):
                continue  # half-written or foreign file: not a model
        return models

    def config(self, model: Model) -> dict:
        try:
            return json.loads(self.blob_path(model.config.digest).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def text_layer(self, model: Model, media_type: str) -> str:
        layer = model.layer(media_type)
        if layer is None:
            return ""
        return self.blob_path(layer.digest).read_text(errors="replace")

    def params(self, model: Model) -> dict:
        text = self.text_layer(model, MT_PARAMS)
        return json.loads(text) if text else {}

    def weights_path(self, model: Model) -> Path:
        layer = model.layer(MT_MODEL)
        if layer is None:
            raise ModelNotFound(f"model '{model.name}' has no weights layer")
        return self.blob_path(layer.digest)

    def projector_path(self, model: Model) -> Path | None:
        layer = model.layer(MT_PROJECTOR)
        return self.blob_path(layer.digest) if layer else None

    def draft_path(self, model: Model) -> Path | None:
        """Small companion model for speculative decoding, if the manifest has one."""
        layer = model.layer(MT_DRAFT)
        return self.blob_path(layer.digest) if layer else None

    # ── writing ──────────────────────────────────────────────────────────
    def has_blob(self, digest: str, size: int | None = None) -> bool:
        path = self.blob_path(digest)
        return path.is_file() and (size is None or path.stat().st_size == size)

    def write_manifest(self, name: ModelName, data: bytes) -> None:
        path = self.manifest_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def delete(self, raw_name: str | ModelName) -> None:
        """Remove a model's manifest and every blob no other model uses."""
        model = self.get(raw_name)
        self.manifest_path(model.name).unlink()
        in_use = set()
        for other in self.list():
            in_use.add(other.config.digest)
            in_use.update(layer.digest for layer in other.layers)
        for digest in {model.config.digest, *(l.digest for l in model.layers)} - in_use:
            self.blob_path(digest).unlink(missing_ok=True)
