from __future__ import annotations

import pytest

from sallm_server import gguf
from sallm_server.names import ModelName
from sallm_server.store import MT_PARAMS, ModelNotFound

from helpers import add_model, make_gguf, model_store


@pytest.mark.parametrize(
    "raw, host, namespace, repo, tag, display",
    [
        ("qwen3-embedding:0.6b", "registry.ollama.ai", "library", "qwen3-embedding", "0.6b", "qwen3-embedding:0.6b"),
        ("gemma4", "registry.ollama.ai", "library", "gemma4", "latest", "gemma4:latest"),
        ("richardyoung/qwythos-9b:Q4_K_M", "registry.ollama.ai", "richardyoung", "qwythos-9b", "Q4_K_M", "richardyoung/qwythos-9b:Q4_K_M"),
        ("hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0", "hf.co", "Qwen", "Qwen3-Embedding-0.6B-GGUF", "Q8_0", "hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0"),
    ],
)
def test_parse_names(raw, host, namespace, repo, tag, display):
    name = ModelName.parse(raw)
    assert (name.host, name.namespace, name.repo, name.tag) == (host, namespace, repo, tag)
    assert name.display == display


@pytest.mark.parametrize("raw", ["", "a/b/c/d", "repo:", ":tag"])
def test_parse_rejects_bad_names(raw):
    with pytest.raises(ValueError):
        ModelName.parse(raw)


def test_store_round_trip(tmp_path):
    store = model_store(tmp_path)
    add_model(store, "qwen3-embedding:0.6b")
    add_model(store, "richardyoung/chat:7b", embedding=False)
    names = sorted(m.name.display for m in store.list())
    assert names == ["qwen3-embedding:0.6b", "richardyoung/chat:7b"]

    model = store.get("qwen3-embedding:0.6b")
    assert len(model.id) == 12
    assert store.config(model)["file_type"] == "Q8_0"
    assert store.params(model)["temperature"] == 0.6
    assert model.layer(MT_PARAMS) is not None
    meta = gguf.read_metadata(store.weights_path(model))
    assert gguf.is_embedding_model(meta)
    assert not gguf.is_embedding_model(gguf.read_metadata(store.weights_path(store.get("richardyoung/chat:7b"))))


def test_delete_keeps_shared_blobs(tmp_path):
    store = model_store(tmp_path)
    add_model(store, "a:1")
    add_model(store, "b:1")  # same content, so the same blobs
    shared = store.weights_path(store.get("a:1"))
    store.delete("a:1")
    assert shared.exists()
    with pytest.raises(ModelNotFound):
        store.get("a:1")
    store.delete("b:1")
    assert not shared.exists()


def test_gguf_skips_large_arrays(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(make_gguf({
        "general.architecture": "llama",
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(1000)],
        "llama.small": [1, 2, 3],
        "general.name": "x",
    }))
    meta = gguf.read_metadata(path)
    assert meta["general.name"] == "x"
    assert meta["llama.small"] == [1, 2, 3]
    assert isinstance(meta["tokenizer.ggml.tokens"], gguf.ArrayInfo)
    assert meta["tokenizer.ggml.tokens"].length == 1000
    assert "tokenizer.ggml.tokens" not in gguf.jsonable(meta)


def test_gguf_rejects_other_files(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"not a model")
    with pytest.raises(gguf.GGUFError):
        gguf.read_metadata(path)
