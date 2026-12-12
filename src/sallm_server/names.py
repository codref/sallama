"""Model names in Ollama's form: ``[host/][namespace/]repo[:tag]``.

    qwen3-embedding:0.6b                   -> registry.ollama.ai/library/qwen3-embedding:0.6b
    richardyoung/qwythos-9b:Q4_K_M         -> registry.ollama.ai/richardyoung/qwythos-9b:Q4_K_M
    hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF   -> hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF:latest
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_HOST = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"
DEFAULT_TAG = "latest"


@dataclass(frozen=True)
class ModelName:
    host: str
    namespace: str
    repo: str
    tag: str

    @classmethod
    def parse(cls, raw: str) -> "ModelName":
        text = (raw or "").strip()
        if not text:
            raise ValueError("empty model name")
        tag = DEFAULT_TAG
        # The tag is after the last ':' that comes after the last '/'.
        slash = text.rfind("/")
        colon = text.rfind(":")
        if colon > slash:
            text, tag = text[:colon], text[colon + 1 :]
        parts = text.split("/")
        if len(parts) == 1:
            host, namespace, repo = DEFAULT_HOST, DEFAULT_NAMESPACE, parts[0]
        elif len(parts) == 2:
            host, namespace, repo = DEFAULT_HOST, parts[0], parts[1]
        elif len(parts) == 3:
            host, namespace, repo = parts
        else:
            raise ValueError(f"invalid model name: {raw!r}")
        if not repo or not tag or not namespace or not host:
            raise ValueError(f"invalid model name: {raw!r}")
        return cls(host=host.lower(), namespace=namespace, repo=repo, tag=tag)

    @property
    def display(self) -> str:
        """The short form Ollama shows: library/ and the default host left out."""
        if self.host == DEFAULT_HOST and self.namespace == DEFAULT_NAMESPACE:
            return f"{self.repo}:{self.tag}"
        if self.host == DEFAULT_HOST:
            return f"{self.namespace}/{self.repo}:{self.tag}"
        return f"{self.host}/{self.namespace}/{self.repo}:{self.tag}"

    @property
    def repository(self) -> str:
        """Path used in registry URLs: ``namespace/repo``."""
        return f"{self.namespace}/{self.repo}"

    def __str__(self) -> str:
        return self.display
