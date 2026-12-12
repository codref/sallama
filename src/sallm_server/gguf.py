"""Read the key/value metadata at the start of a GGUF file.

Only the header is read; tensors are not. Large arrays (the tokenizer's
vocabulary, ~150k strings) are skipped and reported as ``ArrayInfo`` so the
result stays small enough for ``/api/show``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

MAGIC = b"GGUF"

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_STRING = 8
_ARRAY = 9

# Arrays longer than this are summarised instead of returned.
MAX_ARRAY = 64


@dataclass(frozen=True)
class ArrayInfo:
    item_type: int
    length: int


class GGUFError(ValueError):
    pass


def _read(f: BinaryIO, fmt: str):
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise GGUFError("unexpected end of file")
    return struct.unpack(fmt, data)[0]


def _read_string(f: BinaryIO) -> str:
    n = _read(f, "<Q")
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("unexpected end of file")
    return data.decode("utf-8", errors="replace")


def _skip_string(f: BinaryIO) -> None:
    f.seek(_read(f, "<Q"), 1)


def _read_value(f: BinaryIO, vtype: int):
    if vtype in _SCALARS:
        return _read(f, _SCALARS[vtype])
    if vtype == _STRING:
        return _read_string(f)
    if vtype == _ARRAY:
        item_type = _read(f, "<I")
        length = _read(f, "<Q")
        if length <= MAX_ARRAY:
            return [_read_value(f, item_type) for _ in range(length)]
        if item_type in _SCALARS:
            f.seek(struct.calcsize(_SCALARS[item_type]) * length, 1)
        elif item_type == _STRING:
            for _ in range(length):
                _skip_string(f)
        else:  # nested arrays: read through
            for _ in range(length):
                _read_value(f, item_type)
        return ArrayInfo(item_type, length)
    raise GGUFError(f"unknown value type {vtype}")


def read_metadata(path: str | Path) -> dict:
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise GGUFError(f"{path} is not a GGUF file")
        version = _read(f, "<I")
        if version < 2:
            raise GGUFError(f"GGUF version {version} is not supported")
        _tensor_count = _read(f, "<Q")
        kv_count = _read(f, "<Q")
        meta: dict = {"GGUF.version": version}
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = _read(f, "<I")
            meta[key] = _read_value(f, vtype)
        return meta


def architecture(meta: dict) -> str:
    return str(meta.get("general.architecture") or "")


def arch_value(meta: dict, key: str, default=None):
    """``<arch>.<key>``, e.g. ``qwen3.context_length``."""
    return meta.get(f"{architecture(meta)}.{key}", default)


def is_embedding_model(meta: dict) -> bool:
    """Embedding models declare how to pool token vectors into one."""
    return arch_value(meta, "pooling_type") is not None


def jsonable(meta: dict) -> dict:
    """Metadata with skipped arrays left out, for JSON responses."""
    return {k: v for k, v in meta.items() if not isinstance(v, ArrayInfo)}
