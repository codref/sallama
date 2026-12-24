"""Download models over the registry protocol Ollama uses (OCI distribution).

    GET /v2/<namespace>/<repo>/manifests/<tag>
    GET /v2/<namespace>/<repo>/blobs/<digest>      (usually redirects to a CDN)

Works for registry.ollama.ai and for hf.co GGUF repos. Progress is yielded as
the same JSON objects Ollama's ``/api/pull`` streams. Interrupted downloads
resume from the ``-partial`` file.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import AsyncIterator

import httpx

from .names import DEFAULT_HOST, ModelName
from .store import MT_MANIFEST, Store

CHUNK = 1 << 20


class PullError(RuntimeError):
    pass


def registry_base(name: ModelName, default_registry: str) -> str:
    if name.host == DEFAULT_HOST:
        return default_registry.rstrip("/")
    return f"https://{name.host}"


async def pull(
    store: Store,
    raw_name: str,
    *,
    registry: str = "https://registry.ollama.ai",
    client: httpx.AsyncClient | None = None,
    speech_settings=None,
    settings=None,
) -> AsyncIterator[dict]:
    from . import modules, speech

    if modules.catalog_entry(raw_name) is not None and settings is not None:
        async for event in modules.pull(store, raw_name, home=settings.home,
                                        accepted=settings.modules.accept_licenses, client=client):
            yield event
        return

    if speech.catalog_entry(raw_name) is not None:
        python = speech_settings.python if speech_settings else speech.default_python()
        env = speech_settings.env if speech_settings else {}
        accepted = list(getattr(speech_settings, "accept_licenses", []) or [])
        async for event in speech.pull(store, raw_name, python=python, env=env, accepted=accepted):
            yield event
        return
    name = ModelName.parse(raw_name)
    base = f"{registry_base(name, registry)}/v2/{name.repository}"
    own_client = client is None
    client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, read=300.0), follow_redirects=True
    )
    try:
        yield {"status": "pulling manifest"}
        resp = await client.get(
            f"{base}/manifests/{name.tag}", headers={"Accept": MT_MANIFEST}
        )
        if resp.status_code == 404:
            raise PullError(f"model '{name}' not found in the registry")
        resp.raise_for_status()
        manifest_bytes = resp.content
        manifest = json.loads(manifest_bytes)
        blobs = [manifest["config"], *manifest.get("layers", [])]

        for blob in blobs:
            digest, size = blob["digest"], int(blob.get("size", 0))
            status = f"pulling {digest.split(':', 1)[1][:12]}"
            if store.has_blob(digest, size):
                yield {"status": status, "digest": digest, "total": size, "completed": size}
                continue
            async for event in _download(client, store, f"{base}/blobs/{digest}", digest, size):
                yield {"status": status, **event}

        yield {"status": "verifying sha256 digest"}
        yield {"status": "writing manifest"}
        store.write_manifest(name, manifest_bytes)
        yield {"status": "success"}
    finally:
        if own_client:
            await client.aclose()


async def _download(
    client: httpx.AsyncClient, store: Store, url: str, digest: str, size: int
) -> AsyncIterator[dict]:
    final = store.blob_path(digest)
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + "-partial")

    hasher = hashlib.sha256()
    done = 0
    if partial.exists():
        with open(partial, "rb") as f:
            while chunk := f.read(CHUNK):
                hasher.update(chunk)
                done += len(chunk)
    headers = {"Range": f"bytes={done}-"} if done else {}

    async with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code == 200 and done:
            # Server ignored the range: start over.
            hasher, done = hashlib.sha256(), 0
            mode = "wb"
        elif resp.status_code in (200, 206):
            mode = "ab" if done else "wb"
        else:
            raise PullError(f"download of {digest} failed: HTTP {resp.status_code}")
        last = -1
        with open(partial, mode) as f:
            async for chunk in resp.aiter_bytes(CHUNK):
                f.write(chunk)
                hasher.update(chunk)
                done += len(chunk)
                # Report about every 1% so a 20 GB pull is not 20k events.
                step = done * 100 // size if size else 0
                if step != last:
                    last = step
                    yield {"digest": digest, "total": size, "completed": done}

    actual = "sha256:" + hasher.hexdigest()
    if actual != digest:
        partial.unlink(missing_ok=True)
        raise PullError(f"digest mismatch for {digest}: got {actual}")
    os.replace(partial, final)
    yield {"digest": digest, "total": size, "completed": size}
