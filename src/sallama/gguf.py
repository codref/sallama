"""Read the key/value metadata at the start of a GGUF file, and how its
tensors are spread over the layers (``read_tensors``).

Only the header is read; tensor data is not. Large arrays (the tokenizer's
vocabulary, ~150k strings) are skipped and reported as ``ArrayInfo`` so the
result stays small enough for ``/api/show``.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class Tensors:
    """Where a model's bytes are, for planning what goes on the GPU."""

    experts: tuple[int, ...] = ()  # bytes of mixture-of-experts weights, per layer ((): a dense model)
    recurrent: frozenset[int] = field(default_factory=frozenset)  # layers without a KV cache (state-space)
    host: int = 0  # per-layer embeddings: llama-server keeps them in RAM
    layers: tuple[int, ...] = ()  # bytes of each layer, experts included
    output: int = 0  # what comes after the layers, on the last GPU (the embeddings, when they serve as output)

    def offloaded(self, layers: int) -> int:
        """Bytes ``--n-cpu-moe layers`` keeps in RAM (the first layers go first)."""
        return sum(self.experts[:max(0, layers)])


_LAYER = re.compile(r"blk\.(\d+)\.(.+)")


def read_tensors(path: str | Path) -> Tensors:
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise GGUFError(f"{path} is not a GGUF file")
        _read(f, "<I")
        tensor_count, kv_count = _read(f, "<Q"), _read(f, "<Q")
        align = 32
        for _ in range(kv_count):
            key = _read_string(f)
            value = _read_value(f, _read(f, "<I"))
            if key == "general.alignment":
                align = int(value)
        found = []
        for _ in range(tensor_count):
            name = _read_string(f)
            f.seek(8 * _read(f, "<I") + 4, 1)  # dimensions, type
            found.append((_read(f, "<Q"), name))
        data = (f.tell() + align - 1) // align * align
    # A tensor's size is the distance to the next one: right for every
    # quantization, known to us or not.
    found.sort()
    ends = [offset for offset, _ in found[1:]] + [path.stat().st_size - data]
    experts: dict[int, int] = {}
    layers: dict[int, int] = {}
    outside: dict[str, int] = {}
    recurrent, host = set(), 0
    for (offset, name), end in zip(found, ends):
        m = _LAYER.match(name)
        if m is None:
            if name.startswith("per_layer_token_embd"):
                host += end - offset
            else:
                outside[name] = end - offset
            continue
        layer, part = int(m[1]), m[2]
        layers[layer] = layers.get(layer, 0) + end - offset
        if "_exps" in part:
            experts[layer] = experts.get(layer, 0) + end - offset
        elif part.startswith("ssm_"):
            recurrent.add(layer)
    per_layer = tuple(experts.get(i, 0) for i in range(max(experts) + 1)) if experts else ()
    embeddings = outside.pop("token_embd.weight", 0)  # in RAM, unless they are the output too
    output = sum(outside.values()) + (0 if "output.weight" in outside else embeddings)
    return Tensors(per_layer, frozenset(recurrent), host,
                   tuple(layers.get(i, 0) for i in range(max(layers) + 1)) if layers else (), output)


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
