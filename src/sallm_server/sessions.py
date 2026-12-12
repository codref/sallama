"""Session keys for slot affinity (PLAN.md §5, M3).

A request belongs to a conversation: the ``X-Session-Id`` header when the
client sends one, otherwise a hash of how the conversation starts (its
system prompt and first user message), which stays the same turn after turn.
The scheduler gives each conversation its own llama-server slot, so its KV
cache is still there on the next turn.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

HEAD_CHARS = 8192  # of a raw prompt: enough to tell conversations apart
CHARS_PER_TOKEN = 3  # conservative: real text is 3.5-4.5 characters a token
DEFAULT_RESERVE = 4096  # tokens a reply may add when the request sets no limit


def _h(text: str) -> str:
    return hashlib.sha1(text.encode(errors="replace")).hexdigest()[:16]


def _text(content) -> str:
    return content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)


@dataclass(frozen=True)
class Session:
    key: str  # "h:<header>" or "d:<hash of the conversation's start>"
    prefix: str = ""  # hash of the system prompt: conversations that share it share a prefix
    chars: int = 0  # size of the request, for a token estimate
    reserve: int = DEFAULT_RESERVE  # tokens the reply may add

    @property
    def need_tokens(self) -> int:
        """Rough KV size this request ends with (prompt + reply)."""
        return self.chars // CHARS_PER_TOKEN + self.reserve


def _reserve(max_tokens) -> int:
    if isinstance(max_tokens, int) and max_tokens > 0:
        return max_tokens
    return DEFAULT_RESERVE


def from_messages(header: str | None, messages: list, max_tokens=None) -> Session:
    system = ""
    first_user = ""
    chars = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        text = _text(msg.get("content") or "")
        chars += len(text)
        if msg.get("role") == "system" and not system:
            system = text
        elif msg.get("role") == "user" and not first_user:
            first_user = text
    prefix = _h(system) if system else ""
    key = f"h:{header.strip()[:128]}" if header and header.strip() else f"d:{_h(system + chr(0) + first_user)}"
    return Session(key, prefix, chars, _reserve(max_tokens))


def from_prompt(header: str | None, prompt: str, max_tokens=None) -> Session:
    """A raw prompt (``/api/generate`` raw, ``/v1/completions``)."""
    prompt = _text(prompt)
    key = f"h:{header.strip()[:128]}" if header and header.strip() else f"d:{_h(prompt[:HEAD_CHARS])}"
    return Session(key, _h(prompt[:1024]), len(prompt), _reserve(max_tokens))


def file_name(key: str) -> str:
    """Where a parked session's cache goes (llama-server wants a plain file name)."""
    return f"s-{_h(key)}.bin"
