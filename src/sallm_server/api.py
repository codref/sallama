"""HTTP API: Ollama-compatible (/api/*) and OpenAI-compatible (/v1/*).

M1 scope: model listing, show, pull, delete, ps and embeddings. Chat and
generate answer 501 until the chat engine lands.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import struct
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import __version__, gguf
from .config import Settings, load_settings
from .engine import EngineError, InputTooLong
from .gpu import vram_by_pid
from .manager import ModelManager
from .names import ModelName
from .pull import pull
from .store import MT_LICENSE, MT_SYSTEM, MT_TEMPLATE, Model, ModelNotFound, Store


class APIError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# ── embedding core (shared by both APIs) ─────────────────────────────────────

def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


async def embed(
    manager: ModelManager,
    model_name: str,
    inputs: list,
    *,
    truncate: bool = True,
    dimensions: int | None = None,
    keep_alive=None,
) -> dict:
    model = manager.store.get(model_name)
    if manager.kind(model) != "embedding":
        raise APIError(400, f'"{model.name}" does not support embeddings')
    started = time.monotonic()
    requested_at = time.time()
    async with manager.use(model_name, keep_alive) as loaded:
        engine = loaded.engine
        # Loaded by this request: report the load time, as Ollama does.
        load_s = engine.load_seconds if engine.loaded_at >= requested_at else 0.0
        limit = loaded.spec.ctx_per_slot
        try:
            vectors, tokens = await engine.embed(inputs)
        except InputTooLong:
            # Some input is longer than the context: cut it in tokens, keeping
            # room for the BOS/EOS the server adds, as Ollama's truncate does.
            if not truncate:
                raise APIError(400, "input length exceeds the context length") from None
            cut = []
            for item in inputs:
                ids = await engine.tokenize(item) if isinstance(item, str) else list(item)
                cut.append(ids[: max(1, limit - 2)])
            vectors, tokens = await engine.embed(cut)
    if dimensions:
        if dimensions < 1:
            raise APIError(400, "dimensions must be positive")
        vectors = [_normalise(v[:dimensions]) for v in vectors]
    return {
        "embeddings": vectors,
        "prompt_eval_count": tokens,
        "total_duration": int((time.monotonic() - started) * 1e9),
        "load_duration": int(load_s * 1e9),
    }


# ── helpers ──────────────────────────────────────────────────────────────────

def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _details(store: Store, model: Model) -> dict:
    cfg = store.config(model)
    return {
        "parent_model": "",
        "format": cfg.get("model_format", "gguf"),
        "family": cfg.get("model_family", ""),
        "families": cfg.get("model_families") or ([cfg["model_family"]] if cfg.get("model_family") else None),
        "parameter_size": cfg.get("model_type", ""),
        "quantization_level": cfg.get("file_type", ""),
    }


def _model_entry(store: Store, model: Model) -> dict:
    return {
        "name": model.name.display,
        "model": model.name.display,
        "modified_at": _iso(model.modified),
        "size": model.size,
        "digest": model.manifest_digest.split(":", 1)[1],
        "details": _details(store, model),
    }


def _name_from(body: dict) -> str:
    name = body.get("model") or body.get("name")
    if not name:
        raise APIError(400, "model is required")
    return str(name)


async def _json(request: Request) -> dict:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise APIError(400, "invalid JSON body") from None
    if not isinstance(body, dict):
        raise APIError(400, "JSON body must be an object")
    return body


def _texts(raw, *, allow_tokens: bool) -> list:
    """Normalise an ``input`` field to a list of strings (or token lists)."""
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        if not raw:
            return []
        if all(isinstance(x, str) for x in raw):
            return list(raw)
        if allow_tokens and all(isinstance(x, int) for x in raw):
            return [raw]
        if allow_tokens and all(isinstance(x, list) and all(isinstance(t, int) for t in x) for x in raw):
            return list(raw)
    raise APIError(400, "input must be a string or a list of strings")


# ── app ──────────────────────────────────────────────────────────────────────

def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    manager: ModelManager | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    store = store or Store(settings.models_dir)
    manager = manager or ModelManager(settings, store)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title="sallm-server", version=__version__, lifespan=lifespan)
    app.state.settings, app.state.store, app.state.manager = settings, store, manager

    def ollama_error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    def openai_error(status: int, message: str) -> JSONResponse:
        kind = "not_found_error" if status == 404 else "invalid_request_error"
        return JSONResponse({"error": {"message": message, "type": kind, "code": None}}, status_code=status)

    @app.exception_handler(APIError)
    async def _api_error(request: Request, exc: APIError):
        if request.url.path.startswith("/v1/"):
            return openai_error(exc.status, exc.message)
        return ollama_error(exc.status, exc.message)

    @app.exception_handler(ModelNotFound)
    async def _not_found(request: Request, exc: ModelNotFound):
        message = f"{exc}, try pulling it first"
        if request.url.path.startswith("/v1/"):
            return openai_error(404, message)
        return ollama_error(404, message)

    @app.exception_handler(ValueError)
    async def _bad_value(request: Request, exc: ValueError):
        if request.url.path.startswith("/v1/"):
            return openai_error(400, str(exc))
        return ollama_error(400, str(exc))

    @app.exception_handler(EngineError)
    async def _engine_error(request: Request, exc: EngineError):
        if request.url.path.startswith("/v1/"):
            return openai_error(500, str(exc))
        return ollama_error(500, str(exc))

    # ── Ollama API ───────────────────────────────────────────────────────
    @app.get("/")
    @app.head("/")
    async def root():
        return PlainTextResponse("sallm-server is running")

    @app.get("/api/version")
    async def version():
        return {"version": __version__}

    @app.get("/api/tags")
    async def tags():
        models = sorted(store.list(), key=lambda m: m.modified, reverse=True)
        return {"models": [_model_entry(store, m) for m in models]}

    @app.post("/api/show")
    async def show(request: Request):
        body = await _json(request)
        model = store.get(_name_from(body))
        meta = manager.metadata(model)
        kind = manager.kind(model)
        params = store.params(model)
        caps = ["embedding"] if kind == "embedding" else ["completion"]
        if store.projector_path(model):
            caps.append("vision")
        return {
            "license": store.text_layer(model, MT_LICENSE),
            "modelfile": f"# Modelfile generated by sallm-server\nFROM {store.weights_path(model)}\n",
            "parameters": "\n".join(
                f"{k} {json.dumps(x) if isinstance(x, str) else x}"
                for k, v in params.items() for x in (v if isinstance(v, list) else [v])
            ),
            "template": store.text_layer(model, MT_TEMPLATE),
            "system": store.text_layer(model, MT_SYSTEM),
            "details": _details(store, model),
            "model_info": gguf.jsonable(meta),
            "capabilities": caps,
            "modified_at": _iso(model.modified),
        }

    @app.get("/api/ps")
    async def ps():
        vram = vram_by_pid()
        out = []
        for loaded in manager.running():
            expires = loaded.expires_at
            out.append({
                "name": loaded.model.name.display,
                "model": loaded.model.name.display,
                "size": loaded.model.size,
                "digest": loaded.model.manifest_digest.split(":", 1)[1],
                "details": _details(store, loaded.model),
                "expires_at": _iso(datetime.fromtimestamp(expires, tz=timezone.utc)) if expires else None,
                "size_vram": vram.get(loaded.engine.pid or -1, 0),
                "context_length": loaded.spec.ctx_size,
            })
        return {"models": out}

    @app.post("/api/embed")
    async def api_embed(request: Request):
        body = await _json(request)
        name = _name_from(body)
        inputs = _texts(body.get("input", ""), allow_tokens=False)
        result = await embed(
            manager, name, inputs,
            truncate=body.get("truncate", True) is not False,
            dimensions=body.get("dimensions"),
            keep_alive=body.get("keep_alive"),
        )
        return {"model": name, **result}

    @app.post("/api/embeddings")
    async def api_embeddings_legacy(request: Request):
        # Old endpoint: one prompt in, one vector out.
        body = await _json(request)
        name = _name_from(body)
        result = await embed(manager, name, [str(body.get("prompt", ""))], keep_alive=body.get("keep_alive"))
        return {"embedding": result["embeddings"][0]}

    @app.post("/api/pull")
    async def api_pull(request: Request):
        body = await _json(request)
        name = _name_from(body)
        ModelName.parse(name)  # validate before streaming

        async def events():
            try:
                async for event in pull(store, name, registry=settings.registry):
                    yield json.dumps(event) + "\n"
            except Exception as exc:  # report in the stream, as Ollama does
                yield json.dumps({"error": str(exc)}) + "\n"

        if body.get("stream", True) is False:
            last = {}
            async for line in events():
                last = json.loads(line)
            if "error" in last:
                raise APIError(500, last["error"])
            return last
        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.delete("/api/delete")
    async def api_delete(request: Request):
        body = await _json(request)
        name = _name_from(body)
        model = store.get(name)
        await manager.unload(model.name.display)
        store.delete(model.name)
        return {}

    @app.post("/api/chat")
    @app.post("/api/generate")
    async def not_yet():
        raise APIError(501, "chat and generate are not implemented in sallm-server yet (M1: embeddings only)")

    # ── OpenAI API ───────────────────────────────────────────────────────
    @app.get("/v1/models")
    async def v1_models():
        return {
            "object": "list",
            "data": [
                {"id": m.name.display, "object": "model", "created": int(m.modified.timestamp()), "owned_by": m.name.namespace}
                for m in store.list()
            ],
        }

    @app.post("/v1/embeddings")
    async def v1_embeddings(request: Request):
        body = await _json(request)
        name = _name_from(body)
        inputs = _texts(body.get("input"), allow_tokens=True)
        result = await embed(manager, name, inputs, dimensions=body.get("dimensions"))
        as_b64 = body.get("encoding_format") == "base64"

        def encode(vec):
            if as_b64:
                return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode()
            return vec

        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": encode(v)}
                for i, v in enumerate(result["embeddings"])
            ],
            "model": name,
            "usage": {"prompt_tokens": result["prompt_eval_count"], "total_tokens": result["prompt_eval_count"]},
        }

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def v1_not_yet():
        raise APIError(501, "chat completions are not implemented in sallm-server yet (M1: embeddings only)")

    return app
