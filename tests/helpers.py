"""Test helpers: tiny GGUF files and model stores on disk."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from sallm_server.names import ModelName
from sallm_server.store import MT_CONFIG, MT_MANIFEST, MT_MODEL, MT_PARAMS, MT_SYSTEM, MT_TEMPLATE, Store


def _s(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def make_gguf(meta: dict) -> bytes:
    """A GGUF header with the given metadata and no tensors."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
    for key, value in meta.items():
        out += _s(key)
        if isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, int):
            out += struct.pack("<IQ", 10, value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        elif isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        elif isinstance(value, list) and all(isinstance(x, str) for x in value):
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_s(x) for x in value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 5, len(value)) + b"".join(struct.pack("<i", x) for x in value)
        else:
            raise TypeError(value)
    return out


def _blob(store: Store, data: bytes) -> dict:
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    path = store.blob_path(digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"digest": digest, "size": len(data)}


def manifest_bytes(store: Store, layers: list[tuple[str, bytes]], config: dict) -> bytes:
    cfg = _blob(store, json.dumps(config).encode())
    manifest = {
        "schemaVersion": 2,
        "mediaType": MT_MANIFEST,
        "config": {"mediaType": MT_CONFIG, **cfg},
        "layers": [{"mediaType": mt, **_blob(store, data)} for mt, data in layers],
    }
    return json.dumps(manifest).encode()


def add_model(
    store: Store, name: str, *, embedding: bool = True, ctx: int = 32768,
    chat_template: str | None = None, system: str | None = None,
) -> None:
    meta = {"general.architecture": "qwen3", "qwen3.context_length": ctx, "qwen3.embedding_length": 1024}
    if embedding:
        meta["qwen3.pooling_type"] = 3
    if chat_template:
        meta["tokenizer.chat_template"] = chat_template
    layers = [
        (MT_MODEL, make_gguf(meta)),
        (MT_TEMPLATE, b"{{ .Prompt }}"),
        (MT_PARAMS, json.dumps({"stop": ["<|im_end|>"], "temperature": 0.6}).encode()),
    ]
    if system:
        layers.append((MT_SYSTEM, system.encode()))
    config = {"model_format": "gguf", "model_family": "qwen3", "model_type": "595.78M", "file_type": "Q8_0"}
    store.write_manifest(ModelName.parse(name), manifest_bytes(store, layers, config))


def model_store(tmp: Path) -> Store:
    return Store(tmp / "models")
