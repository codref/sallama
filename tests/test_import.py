from __future__ import annotations

from sallm_server.importer import import_models
from sallm_server.store import Store

from helpers import add_model, model_store


def test_import_from_ollama_layout(tmp_path):
    ollama = Store(tmp_path / "ollama")  # same layout as Ollama's store
    add_model(ollama, "gemma3:12b", embedding=False)
    add_model(ollama, "nomic-embed-text:v1.5")
    add_model(ollama, "hf.co/someone/model:Q4_K_M", embedding=False)
    ours = model_store(tmp_path)
    add_model(ours, "nomic-embed-text:v1.5")  # already here

    dry = list(import_models(ollama.root, ours, dry_run=True))
    assert {n for n, what, _ in dry if what.startswith("would import")} == {"gemma3:12b", "hf.co/someone/model:Q4_K_M"}
    assert len(ours.list()) == 1

    done = {n: what for n, what, _ in import_models(ollama.root, ours)}
    assert done["nomic-embed-text:v1.5"] == "already in store"
    assert done["gemma3:12b"] == "imported"
    names = {m.name.display for m in ours.list()}
    assert names == {"gemma3:12b", "nomic-embed-text:v1.5", "hf.co/someone/model:Q4_K_M"}
    m = ours.get("gemma3:12b")
    assert ours.weights_path(m).read_bytes() == ollama.weights_path(ollama.get("gemma3:12b")).read_bytes()


def test_import_only_named_and_missing_blob(tmp_path):
    ollama = Store(tmp_path / "ollama")
    add_model(ollama, "a:1", embedding=False)
    add_model(ollama, "b:1", embedding=False, ctx=4096)
    ollama.weights_path(ollama.get("b:1")).unlink()
    ours = model_store(tmp_path)
    assert [(n, w) for n, w, _ in import_models(ollama.root, ours, ["a:1"])] == [("a:1", "imported")]
    assert dict((n, w) for n, w, _ in import_models(ollama.root, ours))["b:1"].startswith("skipped")
