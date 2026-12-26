"""HTTP API: Ollama-compatible (/api/*) and OpenAI-compatible (/v1/*).

Models run in llama-server, which speaks OpenAI's API: /v1 requests pass
through almost unchanged, Ollama's chat and generate are translated (chat.py).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import re
import struct
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import __version__, audio, chat, gguf, metrics, sessions, speech
from .config import Settings, load_settings
from .engine import EngineCrashed, EngineError, InputTooLong, ModelUnavailable, OutOfMemory, UpstreamError
from .gpu import ram_status, vram_by_pid
from .manager import ModelManager
from .names import ModelName
from .pull import pull
from .scheduler import RequestInfo, current_request
from .store import MT_LICENSE, MT_SYSTEM, MT_TEMPLATE, Model, ModelNotFound, Store

log = logging.getLogger(__name__)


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
        served = _routed_headers(loaded)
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
    manager.stats.request(model.name.display, seconds=time.monotonic() - started, prompt_tokens=tokens)
    if dimensions:
        if dimensions < 1:
            raise APIError(400, "dimensions must be positive")
        vectors = [_normalise(v[:dimensions]) for v in vectors]
    return {
        "embeddings": vectors,
        "prompt_eval_count": tokens,
        "total_duration": int((time.monotonic() - started) * 1e9),
        "load_duration": int(load_s * 1e9),
        "_headers": served,  # popped by the endpoints: who served it, if another model did
    }


# ── chat core ────────────────────────────────────────────────────────────────

def _chat_model(manager: ModelManager, name: str) -> Model:
    model = manager.store.get(name)
    if manager.kind(model) == "embedding":
        raise APIError(400, f'"{model.name}" does not support chat')
    return model


def _with_system(store: Store, model: Model, messages: list) -> list:
    """Add the model's own SYSTEM (from its Modelfile) if the request has none."""
    system = store.text_layer(model, MT_SYSTEM)
    if system and not any(m.get("role") == "system" for m in messages):
        return [{"role": "system", "content": system}, *messages]
    return messages


def _session(body: dict) -> sessions.Session | None:
    """The conversation a chat or completion request belongs to (slot affinity)."""
    info = current_request.get()
    header = info.session_header if info else None
    limit = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict")
    if isinstance(body.get("messages"), list):
        return sessions.from_messages(header, body["messages"], limit)
    if isinstance(body.get("prompt"), str):
        return sessions.from_prompt(header, body["prompt"], limit)
    return None


def _window_header(lease) -> dict[str, str]:
    """The window the request ran with, so clients can size their prompts;
    and, when another model served it (M6 substitution), which."""
    headers = {"X-Context-Window": str(lease.spec.ctx_per_slot)}
    headers.update(_routed_headers(lease))
    return headers


def _routed_headers(lease) -> dict[str, str]:
    if not getattr(lease, "routed_from", None):
        return {}
    return {"X-Sallama-Routed-From": lease.routed_from, "X-Sallama-Served-By": lease.loaded.key}


def _reported_name(manager: ModelManager, name: str, lease) -> str:
    """The model name a response carries: the one asked for, unless
    ``substitute_report`` is "model" and another model answered."""
    if getattr(lease, "routed_from", None) and manager.settings.scheduler.substitute_report == "model":
        return lease.loaded.model.name.display
    return name


def _note_needs(body: dict) -> None:
    """What a model serving this request in place of the named one must take
    (M6): an estimate of the prompt's tokens (generous: 3 characters a
    token, plus the reply limit), images, tools."""
    info = current_request.get()
    if info is None:
        return
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    images, texts = 0, []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else m
        if isinstance(content, list):  # an image is a few hundred tokens, not its base64 text
            pictures = [p for p in content if isinstance(p, dict) and p.get("type") in ("image_url", "input_image")]
            images += len(pictures)
            m = {**m, "content": [p for p in content if p not in pictures]}
        texts.append(json.dumps(m, ensure_ascii=False))
    text = "\n".join(texts) if messages else str(body.get("prompt") or "")
    log_text = text
    if body.get("tools"):
        tools = json.dumps(body["tools"], ensure_ascii=False)
        text, log_text = text + tools, tools + text  # templates put the tools first
    limit = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("n_predict") or 0
    limit = limit if isinstance(limit, int) and limit > 0 else 0
    info.needs = {"prompt_tokens": len(text) // 3 + images * IMAGE_TOKENS + limit,
                  "vision": bool(images), "tools": bool(body.get("tools")),
                  # For the context (M7): the text to count, and room for the reply.
                  # log_text: in the order the engine reads it, for the request
                  # log, which keeps only hashes of it (reqlog.py).
                  "body": body,  # kept only if watch.samples asks (trial.py)
                  "text": text, "log_text": log_text, "image_tokens": images * IMAGE_TOKENS, "reply": min(limit, REPLY_ROOM)}


IMAGE_TOKENS = 1200  # generous, for one image
REPLY_ROOM = 4096  # most tokens kept for the reply when sizing the context, whatever max_tokens says
_TOO_LONG = re.compile(r"\((\d+) tokens\) exceeds the available context|Prompt length (\d+) exceeds")


def _grow_for(exc: Exception) -> bool:
    """The engine counted the prompt and it is too long: note the exact count,
    so that trying again makes the context grow. False if it said something
    else, or this was the second try."""
    info = current_request.get()
    m = _TOO_LONG.search(str(exc)) if isinstance(exc, UpstreamError) else None
    if m is None or info is None or info.needs.get("exact"):
        return False
    info.needs["exact"] = int(m[1] or m[2])
    return True


def _note_num_ctx(body: dict) -> None:
    info, options = current_request.get(), body.get("options")
    value = options.get("num_ctx") if isinstance(options, dict) else None
    if info is not None and isinstance(value, int) and value > 0:
        info.num_ctx = value


def _usage_tokens(usage: dict | None) -> int:
    """Prompt + reply tokens: what the request left in its slot."""
    usage = usage or {}
    if "prompt_tokens" not in usage:
        return -1
    return int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)


def _worth_repeating(exc: EngineError) -> bool:
    """Once more, then: the context can grow to hold the request, or the
    engine crashed before it answered (the next try starts a new one)."""
    if isinstance(exc, EngineCrashed):
        log.warning("%s; trying once more", exc)
        return True
    return _grow_for(exc)


async def _open_stream(manager: ModelManager, name: str, keep_alive, path: str, body: dict):
    """Load the model and open a streamed request to it.

    Returns (exit stack, response, load seconds, lease). Load and request
    errors raise here, so they become a proper HTTP error; the caller closes
    the stack when the stream ends, which also releases the model.
    """
    requested_at = time.time()
    _note_needs(body)
    try:
        return await _try_open(manager, name, keep_alive, path, body, requested_at)
    except EngineError as exc:
        if not _worth_repeating(exc):
            raise
    return await _try_open(manager, name, keep_alive, path, body, requested_at)


async def _try_open(manager: ModelManager, name: str, keep_alive, path: str, body: dict, requested_at: float):
    stack = contextlib.AsyncExitStack()
    try:
        lease = await stack.enter_async_context(manager.use(name, keep_alive, session=_session(body)))
        engine = lease.engine
        load_s = engine.load_seconds if engine.loaded_at >= requested_at else 0.0
        resp = await stack.enter_async_context(engine.stream(path, lease.body(body)))
    except BaseException as exc:
        await stack.aclose()
        if isinstance(exc, Exception) and not isinstance(exc, ModelNotFound):
            manager.stats.request(name, ok=False, error=str(exc)[:300])
        raise
    return stack, resp, load_s, lease


async def _load_only(manager: ModelManager, name: str, keep_alive) -> tuple[float, str]:
    """Ollama loads (or, with keep_alive 0, unloads) on an empty request."""
    requested_at = time.time()
    async with manager.use(name, keep_alive) as loaded:
        engine = loaded.engine
        load_s = engine.load_seconds if engine.loaded_at >= requested_at else 0.0
        reason = "unload" if loaded.keep_alive == 0 else "load"
    return load_s, reason


def _ollama_upstream(store: Store, model: Model, body: dict, messages: list) -> dict:
    """An Ollama chat-style body as a streamed llama-server chat request."""
    up = {
        "model": model.name.display,
        "messages": chat.openai_messages(_with_system(store, model, messages)),
        "stream": True,
        "stream_options": {"include_usage": True},
        **chat.sampling_fields(body.get("options"), store.params(model)),
    }
    if body.get("tools"):
        up["tools"] = body["tools"]
    fmt = chat.response_format(body.get("format"))
    if fmt:
        up["response_format"] = fmt
    kwargs = chat.think_kwargs(body.get("think"))
    if kwargs:
        up["chat_template_kwargs"] = kwargs
    return up


async def ollama_reply(
    manager: ModelManager, name: str, path: str, up: dict, *, stream: bool, generate: bool, keep_alive
):
    """Run a streamed upstream request; answer in Ollama's format."""
    stack, resp, load_s, lease = await _open_stream(manager, name, keep_alive, path, up)
    conv = chat.OllamaStream(_reported_name(manager, name, lease), generate=generate, load_seconds=load_s)

    async def close() -> None:
        lease.tokens = _usage_tokens(conv.usage)
        await stack.aclose()

    headers = _window_header(lease)

    def record(error: str = "") -> None:
        st = conv.stats()
        manager.stats.request(
            name, ok=not error, error=error, seconds=st["total_duration"] / 1e9 - load_s,
            prompt_tokens=st["prompt_eval_count"], cached_tokens=st.get("prompt_cache_count", -1),
            gen_tokens=st["eval_count"], gen_ms=st["eval_duration"] / 1e6,
            prompt_ms=st["prompt_eval_duration"] / 1e6,
        )

    if not stream:
        try:
            async for event in chat.sse_events(resp.aiter_lines()):
                conv.feed(event)
        except Exception as exc:
            record(str(exc)[:300])
            raise
        finally:
            await close()
        record()
        return JSONResponse(conv.whole(), headers=headers)

    async def lines():
        error = ""
        try:
            async for event in chat.sse_events(resp.aiter_lines()):
                for out in conv.feed(event):
                    yield json.dumps(out) + "\n"
            for out in conv.finish():
                yield json.dumps(out) + "\n"
        except Exception as exc:  # headers are gone: report in the stream
            error = str(exc)[:300]
            yield json.dumps({"error": str(exc)}) + "\n"
        finally:
            await close()
            record(error)

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers=headers)


def _last_stats(tail: bytes) -> dict | None:
    """The last SSE event with timings or usage, from the end of a stream."""
    for line in reversed(tail.decode(errors="replace").splitlines()):
        if line.startswith("data:") and ('"timings"' in line or '"usage"' in line):
            try:
                return json.loads(line[5:])
            except json.JSONDecodeError:
                return None
    return None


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

class _WhoIsAsking:
    """Note who sent each request, for its priority class and the request log.

    Plain ASGI (not BaseHTTPMiddleware), so the context variable also holds
    while a streamed response is being sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        info = RequestInfo(
            client=(headers.get("x-sallama-client") or headers.get("x-sallm-client") or "")[:64],
            addr=(scope.get("client") or ("",))[0] or "",
            user_agent=headers.get("user-agent", ""),
            header=headers.get("x-sallama-priority") or headers.get("x-sallm-priority"),
            session_header=headers.get("x-session-id"),
            no_substitute=(headers.get("x-sallama-no-substitute") or "").strip().lower() in ("1", "true", "yes", "on"),
        )
        token = current_request.set(info)
        try:
            await self.app(scope, receive, send)
        finally:
            current_request.reset(token)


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

    app = FastAPI(title="sallama", version=__version__, lifespan=lifespan)
    app.add_middleware(_WhoIsAsking)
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

    @app.exception_handler(UpstreamError)
    async def _upstream_error(request: Request, exc: UpstreamError):
        status = exc.status if 400 <= exc.status < 500 else 500
        if request.url.path.startswith("/v1/"):
            return openai_error(status, exc.message)
        return ollama_error(status, exc.message)

    @app.exception_handler(OutOfMemory)
    async def _out_of_memory(request: Request, exc: OutOfMemory):
        """Lack of memory is 503, not 500 (M6): with Retry-After and code
        model_unavailable when the model cannot be loaded now."""
        headers, code = {}, None
        if isinstance(exc, ModelUnavailable):
            headers["Retry-After"] = str(exc.retry_after)
            code = "model_unavailable"
        if request.url.path.startswith("/v1/"):
            body = {"error": {"message": str(exc), "type": "server_error", "code": code}}
        else:
            body = {"error": str(exc), **({"code": code} if code else {})}
        return JSONResponse(body, status_code=503, headers=headers)

    @app.exception_handler(EngineError)
    async def _engine_error(request: Request, exc: EngineError):
        if request.url.path.startswith("/v1/"):
            return openai_error(500, str(exc))
        return ollama_error(500, str(exc))

    # ── Ollama API ───────────────────────────────────────────────────────
    @app.get("/")
    @app.head("/")
    async def root():
        return PlainTextResponse("sallama is running")

    @app.get("/metrics")
    async def prometheus():
        gpus = await asyncio.to_thread(manager._gpu_reader)
        ram = await asyncio.to_thread(ram_status)
        return PlainTextResponse(metrics.render(manager, gpus, ram),
                                 media_type="text/plain; version=0.0.4; charset=utf-8")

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
        if speech.is_speech(model):
            cfg = speech.config(store, model)
            return {
                "license": "", "modelfile": "", "parameters": "", "template": "", "system": "",
                "details": _details(store, model),
                "model_info": {"speech.family": cfg.get("family"), "speech.backend": cfg.get("backend"),
                               "speech.model": cfg.get("model")},
                "capabilities": [cfg.get("family")],
                "modified_at": _iso(model.modified),
            }
        meta = manager.metadata(model)
        kind = manager.kind(model)
        params = store.params(model)
        caps = ["embedding"] if kind == "embedding" else ["completion"]
        window = manager.context_window(model)
        if kind != "embedding":
            template = str(meta.get("tokenizer.chat_template") or "")
            if "tools" in template:
                caps.append("tools")
            if "enable_thinking" in template or "reasoning_content" in template:
                caps.append("thinking")
            if store.projector_path(model):
                caps.append("vision")
        return {
            "license": store.text_layer(model, MT_LICENSE),
            "modelfile": f"# Modelfile generated by sallama\nFROM {store.weights_path(model)}\n",
            "parameters": "\n".join(
                f"{k} {json.dumps(x) if isinstance(x, str) else x}"
                for k, v in {**params, "num_ctx": window}.items() for x in (v if isinstance(v, list) else [v])
            ),
            "template": store.text_layer(model, MT_TEMPLATE),
            "system": store.text_layer(model, MT_SYSTEM),
            "details": _details(store, model),
            "model_info": gguf.jsonable(meta),
            "capabilities": caps,
            "modified_at": _iso(model.modified),
            # Not in Ollama's API: the window as served (model_info keeps the
            # trained length from the GGUF).
            "context_window": window,
            # What it grows to when a request needs more (M7).
            "context_window_max": await manager.context_window_max(model),
        }

    @app.get("/api/ps")
    async def ps():
        vram = vram_by_pid()
        out = []
        for loaded in manager.running():
            expires = loaded.expires_at
            out.append({
                # An extra speech instance shows as model@device; "model" stays the model.
                "name": loaded.key,
                "model": loaded.model.name.display,
                "size": loaded.model.size,
                "digest": loaded.model.manifest_digest.split(":", 1)[1],
                "details": _details(store, loaded.model),
                "expires_at": _iso(datetime.fromtimestamp(expires, tz=timezone.utc)) if expires else None,
                "size_vram": vram.get(loaded.engine.pid or -1, 0),
                "context_length": loaded.spec.ctx_size,
                # Not in Ollama's API: weights kept in RAM to spare the GPU (M7).
                "size_ram": manager.offloaded_bytes(loaded),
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
        headers = result.pop("_headers")
        return JSONResponse({"model": name, **result}, headers=headers)

    @app.post("/api/embeddings")
    async def api_embeddings_legacy(request: Request):
        # Old endpoint: one prompt in, one vector out.
        body = await _json(request)
        name = _name_from(body)
        result = await embed(manager, name, [str(body.get("prompt", ""))], keep_alive=body.get("keep_alive"))
        return JSONResponse({"embedding": result["embeddings"][0]}, headers=result["_headers"])

    @app.post("/api/pull")
    async def api_pull(request: Request):
        body = await _json(request)
        name = _name_from(body)
        ModelName.parse(name)  # validate before streaming

        async def events():
            try:
                async for event in pull(store, name, registry=settings.registry, speech_settings=settings.speech,
                                        settings=settings):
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
        await manager.unload_all(model.name.display)
        store.delete(model.name)
        return {}

    @app.post("/api/chat")
    async def api_chat(request: Request):
        body = await _json(request)
        name = _name_from(body)
        model = _chat_model(manager, name)
        keep_alive = body.get("keep_alive")
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            raise APIError(400, "messages must be a list")
        if not messages:
            load_s, reason = await _load_only(manager, name, keep_alive)
            return {
                "model": name, "created_at": chat.now_iso(),
                "message": {"role": "assistant", "content": ""},
                "done_reason": reason, "done": True, "load_duration": int(load_s * 1e9),
            }
        up = _ollama_upstream(store, model, body, messages)
        _note_num_ctx(body)
        return await ollama_reply(
            manager, name, "/v1/chat/completions", up,
            stream=body.get("stream", True) is not False, generate=False, keep_alive=keep_alive,
        )

    @app.post("/api/generate")
    async def api_generate(request: Request):
        body = await _json(request)
        name = _name_from(body)
        model = _chat_model(manager, name)
        keep_alive = body.get("keep_alive")
        prompt = body.get("prompt") or ""
        images = body.get("images") or []
        if body.get("suffix"):
            raise APIError(400, "suffix (fill-in-the-middle) is not supported")
        if not prompt and not images:
            load_s, reason = await _load_only(manager, name, keep_alive)
            return {
                "model": name, "created_at": chat.now_iso(), "response": "",
                "done": True, "done_reason": reason, "load_duration": int(load_s * 1e9),
            }
        stream = body.get("stream", True) is not False
        _note_num_ctx(body)
        if body.get("raw"):
            # Prompt already formatted by the caller: no chat template.
            up = {
                "model": name, "prompt": prompt, "stream": True,
                "stream_options": {"include_usage": True},
                **chat.sampling_fields(body.get("options"), store.params(model)),
            }
            return await ollama_reply(
                manager, name, "/v1/completions", up, stream=stream, generate=True, keep_alive=keep_alive,
            )
        messages = []
        if body.get("system"):
            messages.append({"role": "system", "content": body["system"]})
        messages.append({"role": "user", "content": prompt, "images": images})
        up = _ollama_upstream(store, model, body, messages)
        return await ollama_reply(
            manager, name, "/v1/chat/completions", up, stream=stream, generate=True, keep_alive=keep_alive,
        )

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
        headers = result.pop("_headers")
        as_b64 = body.get("encoding_format") == "base64"

        def encode(vec):
            if as_b64:
                return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode()
            return vec

        out = {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": encode(v)}
                for i, v in enumerate(result["embeddings"])
            ],
            "model": name,
            "usage": {"prompt_tokens": result["prompt_eval_count"], "total_tokens": result["prompt_eval_count"]},
        }
        return JSONResponse(out, headers=headers)

    audio.add_routes(app, settings, store, manager)  # before the /v1/{rest} catch-all

    async def v1_passthrough(request: Request, path: str):
        body = await _json(request)
        name = _name_from(body)
        model = _chat_model(manager, name)
        up = dict(body)
        keep_alive = up.pop("keep_alive", None)
        think = chat.openai_think(up)
        up.pop("think", None)
        up.pop("reasoning", None)
        if think is not None:
            up["chat_template_kwargs"] = {**(up.get("chat_template_kwargs") or {}), **chat.think_kwargs(think)}
        if path == "/v1/chat/completions":
            up["messages"] = _with_system(store, model, list(up.get("messages") or []))
        for key, value in chat.sampling_fields(None, store.params(model)).items():
            up.setdefault(key, value)  # Modelfile parameters are defaults only
        up["model"] = name

        started = time.monotonic()

        def record(reply: dict | None, error: str = "") -> None:
            reply = reply or {}
            t, usage = reply.get("timings") or {}, reply.get("usage") or {}
            manager.stats.request(
                name, ok=not error, error=error, seconds=time.monotonic() - started,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                cached_tokens=int(t["cache_n"]) if "cache_n" in t else -1,
                gen_tokens=int(usage.get("completion_tokens") or t.get("predicted_n") or 0),
                gen_ms=float(t.get("predicted_ms") or 0), prompt_ms=float(t.get("prompt_ms") or 0),
            )

        if not up.get("stream"):
            _note_needs(up)

            async def once():
                async with manager.use(name, keep_alive, session=_session(up)) as lease:
                    reply = await lease.engine.request(path, lease.body(up))
                    lease.tokens = _usage_tokens(reply.get("usage"))
                    if lease.routed_from and isinstance(reply, dict):
                        reply["model"] = _reported_name(manager, name, lease)
                    return reply, _window_header(lease)

            try:
                try:
                    reply, headers = await once()
                except EngineError as exc:
                    if not _worth_repeating(exc):
                        raise
                    reply, headers = await once()
            except Exception as exc:
                record(None, str(exc)[:300])
                raise
            record(reply)
            return JSONResponse(reply, headers=headers)

        stack, resp, _, lease = await _open_stream(manager, name, keep_alive, path, up)

        async def passthrough():
            tail = b""  # the last event carries usage and timings
            error = ""
            try:
                async for chunk in resp.aiter_raw():
                    tail = (tail + chunk)[-16384:]
                    yield chunk
            except Exception as exc:
                error = str(exc)[:300]
                raise
            finally:
                last = _last_stats(tail)
                lease.tokens = _usage_tokens((last or {}).get("usage"))
                await stack.aclose()
                record(last, error)

        return StreamingResponse(passthrough(), media_type="text/event-stream", headers=_window_header(lease))

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request):
        return await v1_passthrough(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def v1_completions(request: Request):
        return await v1_passthrough(request, "/v1/completions")

    @app.post("/v1/{rest:path}")
    async def v1_other(rest: str, request: Request):
        """Any other llama-server endpoint (e.g. /v1/rerank, /v1/systemone),
        forwarded unchanged to the engine of the model named in the body."""
        body = await _json(request)
        name = _name_from(body)
        store.get(name)
        keep_alive = body.pop("keep_alive", None)
        _note_needs(body)
        async with manager.use(name, keep_alive, session=_session(body)) as lease:
            return JSONResponse(await lease.engine.request(f"/v1/{rest}", lease.body({**body, "model": name})),
                                headers=_routed_headers(lease))

    return app
