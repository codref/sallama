from __future__ import annotations

import asyncio
import hashlib
import json

import httpx
import pytest

from sallm_server.pull import PullError, pull
from sallm_server.store import MT_CONFIG, MT_MANIFEST, MT_MODEL

from helpers import model_store

WEIGHTS = b"GGUF" + b"\x00" * 5000
CONFIG = json.dumps({"model_format": "gguf"}).encode()


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _registry(blobs: dict[str, bytes], *, honour_range: bool = True, calls: list | None = None):
    manifest = json.dumps({
        "schemaVersion": 2,
        "mediaType": MT_MANIFEST,
        "config": {"mediaType": MT_CONFIG, "digest": _digest(CONFIG), "size": len(CONFIG)},
        "layers": [{"mediaType": MT_MODEL, "digest": _digest(WEIGHTS), "size": len(WEIGHTS)}],
    }).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append((request.url.path, request.headers.get("range")))
        path = request.url.path
        if path == "/v2/library/tiny/manifests/1b":
            return httpx.Response(200, content=manifest)
        if "/blobs/" in path:
            data = blobs[path.rsplit("/", 1)[1]]
            rng = request.headers.get("range")
            if rng and honour_range:
                start = int(rng.split("=")[1].rstrip("-"))
                return httpx.Response(206, content=data[start:])
            return httpx.Response(200, content=data)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _run(store, transport, name="tiny:1b"):
    async def go():
        async with httpx.AsyncClient(transport=transport) as client:
            return [e async for e in pull(store, name, registry="https://registry.test", client=client)]
    return asyncio.run(go())


def test_pull_writes_blobs_and_manifest(tmp_path):
    store = model_store(tmp_path)
    blobs = {_digest(WEIGHTS): WEIGHTS, _digest(CONFIG): CONFIG}
    events = _run(store, _registry(blobs))
    assert events[0] == {"status": "pulling manifest"}
    assert events[-1] == {"status": "success"}
    model = store.get("tiny:1b")
    assert store.weights_path(model).read_bytes() == WEIGHTS


def test_pull_resumes_partial_download(tmp_path):
    store = model_store(tmp_path)
    blobs = {_digest(WEIGHTS): WEIGHTS, _digest(CONFIG): CONFIG}
    final = store.blob_path(_digest(WEIGHTS))
    final.parent.mkdir(parents=True)
    final.with_name(final.name + "-partial").write_bytes(WEIGHTS[:1000])
    calls = []
    _run(store, _registry(blobs, calls=calls))
    assert (f"/v2/library/tiny/blobs/{_digest(WEIGHTS)}", "bytes=1000-") in calls
    assert final.read_bytes() == WEIGHTS


def test_pull_restarts_when_range_ignored(tmp_path):
    store = model_store(tmp_path)
    blobs = {_digest(WEIGHTS): WEIGHTS, _digest(CONFIG): CONFIG}
    final = store.blob_path(_digest(WEIGHTS))
    final.parent.mkdir(parents=True)
    final.with_name(final.name + "-partial").write_bytes(WEIGHTS[:1000])
    _run(store, _registry(blobs, honour_range=False))
    assert final.read_bytes() == WEIGHTS


def test_pull_rejects_corrupt_blob(tmp_path):
    store = model_store(tmp_path)
    blobs = {_digest(WEIGHTS): WEIGHTS[:-1] + b"X", _digest(CONFIG): CONFIG}
    with pytest.raises(PullError, match="digest mismatch"):
        _run(store, _registry(blobs))
    assert store.list() == []


def test_pull_unknown_model(tmp_path):
    with pytest.raises(PullError, match="not found"):
        _run(model_store(tmp_path), _registry({}), name="nope:1")


def test_pull_skips_blobs_already_present(tmp_path):
    store = model_store(tmp_path)
    blobs = {_digest(WEIGHTS): WEIGHTS, _digest(CONFIG): CONFIG}
    _run(store, _registry(blobs))
    calls = []
    _run(store, _registry(blobs, calls=calls))
    assert not any("/blobs/" in path for path, _ in calls)
