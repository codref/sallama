"""Translate between Ollama's chat API and llama-server's OpenAI API.

llama-server applies the model's own Jinja chat template (``--jinja``), parses
tool calls and splits reasoning into ``reasoning_content``. This module only
maps request fields one way and streamed chunks the other way.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone

# Ollama option name -> llama-server request field. Others are dropped.
_OPTION_FIELDS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "typical_p": "typical_p",
    "repeat_penalty": "repeat_penalty",
    "repeat_last_n": "repeat_last_n",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "seed": "seed",
    "stop": "stop",
    "mirostat": "mirostat",
    "mirostat_tau": "mirostat_tau",
    "mirostat_eta": "mirostat_eta",
    "num_keep": "n_keep",
}

_EFFORTS = {"low", "medium", "high", "max"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sampling_fields(options: dict | None, defaults: dict | None = None) -> dict:
    """Ollama ``options`` (over the model's Modelfile params) as request fields."""
    merged = {**(defaults or {}), **(options or {})}
    out = {}
    for key, value in merged.items():
        if key in _OPTION_FIELDS and value is not None:
            out[_OPTION_FIELDS[key]] = value
    n = merged.get("num_predict")
    if isinstance(n, int) and n >= 0:
        out["max_tokens"] = n
    return out


def think_kwargs(think) -> dict:
    """``chat_template_kwargs`` for Ollama's ``think`` (bool or effort level).

    Templates of thinking models switch on ``enable_thinking``; gpt-oss style
    templates also read ``reasoning_effort``. Unset leaves the template's own
    default.
    """
    if think is None:
        return {}
    if isinstance(think, str):
        level = think.strip().lower()
        if level in ("false", "none", "off", "0"):
            return {"enable_thinking": False}
        if level in ("true", "on", "1"):
            return {"enable_thinking": True}
        if level in _EFFORTS:
            return {"enable_thinking": True, "reasoning_effort": level}
        raise ValueError(f"invalid think value {think!r}")
    return {"enable_thinking": bool(think)}


def openai_think(body: dict) -> object:
    """Thinking intent from an OpenAI-style body: Ollama's ``think``,
    ``reasoning_effort``, or OpenRouter's ``reasoning`` object. None if unset."""
    if "think" in body:
        return body["think"]
    if body.get("reasoning_effort"):
        return body["reasoning_effort"]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        if reasoning.get("enabled") is False or reasoning.get("effort") == "none":
            return False
        if reasoning.get("effort"):
            return reasoning["effort"]
        return True
    return None


def response_format(fmt) -> dict | None:
    """Ollama ``format``: "json" or a JSON schema."""
    if not fmt:
        return None
    if fmt == "json":
        return {"type": "json_object"}
    if isinstance(fmt, dict):
        return {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    raise ValueError("format must be \"json\" or a JSON schema object")


def _image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def image_part(b64: str) -> dict:
    try:
        head = base64.b64decode(b64[:64] + "=" * (-len(b64[:64]) % 4), validate=False)
    except ValueError:
        raise ValueError("images must be base64 strings") from None
    return {"type": "image_url", "image_url": {"url": f"data:{_image_mime(head)};base64,{b64}"}}


def openai_messages(messages: list) -> list[dict]:
    """Ollama chat messages -> OpenAI chat messages."""
    out = []
    for msg in messages:
        if not isinstance(msg, dict) or "role" not in msg:
            raise ValueError("each message needs a role")
        role = msg["role"]
        content = msg.get("content") or ""
        images = msg.get("images") or []
        new: dict = {"role": role}
        if images:
            new["content"] = ([{"type": "text", "text": content}] if content else []) + [
                image_part(i) for i in images
            ]
        else:
            new["content"] = content
        if msg.get("thinking"):
            new["reasoning_content"] = msg["thinking"]
        if msg.get("tool_calls"):
            calls = []
            for i, call in enumerate(msg["tool_calls"]):
                fn = call.get("function") or {}
                args = fn.get("arguments", {})
                calls.append({
                    "id": call.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    },
                })
            new["tool_calls"] = calls
        if role == "tool":
            if msg.get("tool_call_id"):
                new["tool_call_id"] = msg["tool_call_id"]
            if msg.get("tool_name"):
                new["name"] = msg["tool_name"]
        out.append(new)
    return out


# ── streamed reply -> Ollama chunks ──────────────────────────────────────────

async def sse_events(lines: AsyncIterator[str]) -> AsyncIterator[dict]:
    """Parse ``data: {...}`` lines from an OpenAI-style event stream."""
    async for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        if data:
            yield json.loads(data)


class OllamaStream:
    """Turns OpenAI chat chunks into Ollama ``/api/chat`` or ``/api/generate``
    chunks. Tool calls are collected and sent whole, as Ollama does."""

    def __init__(self, model: str, *, generate: bool = False, load_seconds: float = 0.0):
        self.model = model
        self.generate = generate
        self.started = time.monotonic()
        self.load_seconds = load_seconds
        self.content: list[str] = []
        self.thinking: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.finish_reason = None
        self.usage: dict = {}
        self.timings: dict = {}

    def _chunk(self, content: str = "", thinking: str = "", tool_calls=None) -> dict:
        base = {"model": self.model, "created_at": now_iso()}
        if self.generate:
            base["response"] = content
            if thinking:
                base["thinking"] = thinking
        else:
            message = {"role": "assistant", "content": content}
            if thinking:
                message["thinking"] = thinking
            if tool_calls:
                message["tool_calls"] = tool_calls
            base["message"] = message
        base["done"] = False
        return base

    def feed(self, event: dict) -> list[dict]:
        """One OpenAI chunk in, zero or more Ollama chunks out."""
        if event.get("usage"):
            self.usage = event["usage"]
        if event.get("timings"):
            self.timings = event["timings"]
        out = []
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            text = delta.get("content") or choice.get("text") or ""
            reasoning = delta.get("reasoning_content") or ""
            if text or reasoning:
                self.content.append(text)
                self.thinking.append(reasoning)
                out.append(self._chunk(text, reasoning))
            for call in delta.get("tool_calls") or []:
                slot = self.tool_calls.setdefault(call.get("index", len(self.tool_calls)), {"name": "", "arguments": "", "id": None})
                fn = call.get("function") or {}
                if call.get("id"):
                    slot["id"] = call["id"]
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        return out

    def ollama_tool_calls(self) -> list[dict]:
        calls = []
        for index in sorted(self.tool_calls):
            slot = self.tool_calls[index]
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"] else {}
            except json.JSONDecodeError:
                args = slot["arguments"]
            call = {"function": {"index": index, "name": slot["name"], "arguments": args}}
            if slot["id"]:
                call["id"] = slot["id"]
            calls.append(call)
        return calls

    def finish(self) -> list[dict]:
        """Closing chunk(s): tool calls if any, then the ``done`` summary."""
        out = []
        if self.tool_calls and not self.generate:
            out.append(self._chunk(tool_calls=self.ollama_tool_calls()))
        final = self._chunk()
        final["done"] = True
        final["done_reason"] = "length" if self.finish_reason == "length" else "stop"
        final.update(self.stats())
        out.append(final)
        return out

    def stats(self) -> dict:
        t = self.timings
        prompt_tokens = self.usage.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = int(t.get("prompt_n", 0)) + int(t.get("cache_n", 0))
        eval_count = self.usage.get("completion_tokens", t.get("predicted_n", 0))
        out = {
            "total_duration": int((time.monotonic() - self.started) * 1e9 + self.load_seconds * 1e9),
            "load_duration": int(self.load_seconds * 1e9),
            "prompt_eval_count": int(prompt_tokens),
            "prompt_eval_duration": int(float(t.get("prompt_ms", 0)) * 1e6),
            "eval_count": int(eval_count),
            "eval_duration": int(float(t.get("predicted_ms", 0)) * 1e6),
        }
        if "cache_n" in t:
            # Not in Ollama's API: prompt tokens reused from the KV cache.
            out["prompt_cache_count"] = int(t["cache_n"])
        return out

    def whole(self) -> dict:
        """Non-streaming reply: everything in one object."""
        final = self.finish()[-1]
        text = "".join(self.content)
        thinking = "".join(self.thinking)
        if self.generate:
            final["response"] = text
            if thinking:
                final["thinking"] = thinking
        else:
            final["message"] = {"role": "assistant", "content": text}
            if thinking:
                final["message"]["thinking"] = thinking
            if self.tool_calls:
                final["message"]["tool_calls"] = self.ollama_tool_calls()
        return final
