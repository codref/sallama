"""The model watch (M9): names, gates, evidence, and a check against recorded
answers of the public lists. Nothing here goes on the network."""

from __future__ import annotations

import asyncio
import stat
import time

import httpx
import pytest

from sallama import trial, watch
from sallama.admin import create_admin_app
from sallama.config import ModelSettings, Settings, load_settings
from sallama.manager import ModelManager
from sallama.reqlog import RequestLog
from sallama.scheduler import RequestInfo, current_request
from sallama.stats import Event
from sallama.watch import Ours, Verdict, Watch, choose_file, compare, key, successor, version

from helpers import GB, FakeGpuHost, add_model, model_store

CARDS = {0: 16 * GB, 1: 16 * GB}
RAM = 64 * GB


# ── names ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("a, b", [
    ("google/gemma-4-26B-A4B-it", "Gemma 4 26B A4B"), ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B"),
    ("google/gemma-4-E4B-it", "gemma4-e4b-it-qat"), ("Qwen4-35B-A3B", "qwen4-35b-a3b"),
    ("Kimi K3 (Max)", "kimi-k3"), ("nvidia/Nemotron-9B-NVFP4", "Nemotron 9B")])
def test_one_model_spelled_two_ways(a, b):
    assert key(a) == key(b)


@pytest.mark.parametrize("a, b", [
    ("Qwen3.8-27B", "Qwen3.5-27B"), ("gemma4-e4b", "gemma4-e2b"), ("Muse-Glimmer-1.5-30B", "Muse-Glimmer-30B"),
    ("Qwen4-35B-A3B", "Qwen4-35B-A3B-Uncensored")])
def test_different_models_keep_different_names(a, b):
    assert key(a) != key(b)


def test_a_successor_is_the_same_family_newer_and_about_the_same_size():
    ours = version("bonsai-2-27b")
    assert successor(ours, version("Ternary-Bonsai-2.5-27B-GGUF"))
    assert not successor(ours, version("Ternary-Bonsai-2-27B-gguf"))  # the one we have
    assert not successor(ours, version("Ternary-Bonsai-2.5-9B-GGUF"))
    assert not successor(ours, version("Qwen3.8-27B"))
    assert version("DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED") is None  # somebody's mixture
    assert version("Qwen4-35B-A3B-Uncensored") is None
    assert version("gpt-oss-20b") is None  # no version to compare


# ── does it fit ──────────────────────────────────────────────────────────────

def files(**sizes):
    return [{"path": p.replace("__", "/") + ".gguf", "size": int(gb * GB)} for p, gb in sizes.items()]


def test_the_best_quality_that_fits_on_one_card():
    f = files(**{"m-Q2_K": 6, "m-Q4_K_M": 10, "m-Q6_K": 13, "m-Q8_0": 17, "mmproj-F16": 0.9})
    chosen, where = choose_file(f, False, CARDS, RAM, False)
    assert chosen["path"] == "m-Q6_K.gguf" and chosen["size"] == int(13.9 * GB) and where == "one GPU"


def test_too_large_for_one_card_takes_the_smallest_good_one():
    f = files(**{"m-Q2_K": 12, "m-IQ4_XS": 18, "m-Q8_0": 28})
    assert choose_file(f, False, CARDS, RAM, False)[1] == "both GPUs"  # not the 2-bit file, which fits on one
    assert choose_file(f, True, CARDS, RAM, False)[1].startswith("one GPU, part of its experts in RAM")
    assert choose_file(f, False, CARDS, RAM, True)[0]["path"] == "m-Q2_K.gguf"  # made for two bits
    assert choose_file(files(**{"m-Q4_K_M": 60}), False, CARDS, RAM, False) is None


def test_companions_are_not_the_model_and_parts_count_together():
    f = files(**{"mtp-m-Q8_0": 4, "MTP__m-Q4_0": 3, "UD-Q4_K_XL__m-UD-Q4_K_XL-00001-of-00002": 40,
                 "UD-Q4_K_XL__m-UD-Q4_K_XL-00002-of-00002": 40, "m-dflash-Q8_0": 1})
    assert choose_file(f, False, CARDS, RAM, False) is None
    assert choose_file(f, False, {0: 90 * GB}, RAM, False)[0]["size"] == 80 * GB


# ── evidence ─────────────────────────────────────────────────────────────────

def ours(name="gemma4:26b", *keys, **more):
    return Ours(name, "completion", 15 * GB, set(keys or {"mine"}), version(name.replace(":", "-")), **more)


def votes(key, rating, margin=5):
    return {"key": key, "name": key, "rating": rating, "low": rating - margin, "high": rating + margin, "votes": 9000}


def score(key, value, source="its maker", outside=False, low=False):
    return {"model": key, "key": key, "value": value, "source": source, "outside": outside, "low": low}


def test_votes_count_only_beyond_the_margins():
    assert compare(ours(), "new", [votes("mine", 1430), votes("new", 1450)], {}).better
    even = compare(ours(), "new", [votes("mine", 1430), votes("new", 1438)], {})
    assert not (even.better or even.look or even.worse)
    assert compare(ours(), "new", [votes("mine", 1450), votes("new", 1430)], {}).worse


def test_a_makers_own_scores_are_worth_a_look_at_most():
    gpqa, pro = "Idavidrein/gpqa", "TIGER-Lab/MMLU-Pro"
    one = {gpqa: [score("mine", 60), score("new", 100)]}
    assert compare(ours(), "new", [], one) == Verdict(why=["GPQA: 100 against 60 (says its maker)"])
    two = {**one, pro: [score("mine", 70), score("new", 80)]}
    v = compare(ours(), "new", [], two)
    assert v.look and not v.better
    outside = {**one, pro: [score("mine", 70), score("new", 80, "Artificial Analysis", True)]}
    assert compare(ours(), "new", [], outside).better  # two sources, one of them not the maker
    assert not compare(ours(), "new", [votes("mine", 1450), votes("new", 1400)], outside).better  # people disagree


# ── a whole check ────────────────────────────────────────────────────────────

class Lists:
    """The public lists, recorded; every URL asked is kept."""

    def __init__(self):
        self.asked: list[str] = []
        self.down: set[str] = set()
        self.arena = [("gemma-4-26b-it", 1438), ("newstar-3-26b", 1470), ("giant-1-900b", 1500), ("oldie-1-20b", 1300)]
        self.repos = [
            self.repo("maker/Newstar-3-26B-GGUF", "maker/Newstar-3-26B"),
            self.repo("copier/Newstar-3-26B-GGUF", "maker/Newstar-3-26B", downloads=20_000),
            self.repo("tuner/Newstar-3-26B-Uncensored-GGUF", "maker/Newstar-3-26B", downloads=900_000),
            self.repo("maker/Giant-1-900B-GGUF", "maker/Giant-1-900B"),
            self.repo("prism/Ternary-Bonsai-2.5-27B-GGUF", "Qwen/Qwen3.8-27B"),
        ]
        self.trees = {"maker/Newstar-3-26B-GGUF": {"Newstar-3-26B-Q4_K_M.gguf": 12, "Newstar-3-26B-Q8_0.gguf": 26},
                      "maker/Giant-1-900B-GGUF": {"Giant-1-900B-Q4_K_M.gguf": 500},
                      "prism/Ternary-Bonsai-2.5-27B-GGUF": {"Ternary-Bonsai-2.5-27B-Q2_0.gguf": 7.7}}
        self.asr = [("nvidia/parakeet-tdt-0.6b-v3", 6.3), ("openai/whisper-large-v3", 7.4), ("lab/Great-ASR-1B", 4.8)]
        self.manifest = {"layers": [{"digest": "sha256:" + "e" * 64, "size": 5 * GB}]}
        self.mteb = {}

    @staticmethod
    def repo(name, base, *, arch="qwen3", downloads=500_000, tools=True, ctx=131072, task="text-generation"):
        return {"id": name, "downloads": downloads, "createdAt": "2026-12-01T00:00:00Z", "pipeline_tag": task,
                "gguf": {"architecture": arch, "context_length": ctx, "chat_template": "{{tools}}" if tools else ""},
                "cardData": {"base_model": [base], "license": "apache-2.0"}}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        self.asked.append(str(url))
        if any(part in str(url) for part in self.down):
            return httpx.Response(503)
        if url.host == "datasets-server.huggingface.co":
            rows = [{"row": {"model_name": n, "license": "Apache 2.0", "rating": r, "rating_lower": r - 5,
                             "rating_upper": r + 5, "vote_count": 9000, "category": "overall"}} for n, r in self.arena]
            return httpx.Response(200, json={"rows": rows})
        if url.path.endswith("/leaderboard"):
            rows = [{"modelId": m, "value": v, "source": {"name": "open-asr-leaderboard"}, "lower_is_better": True}
                    for m, v in self.asr] if "asr" in url.path else []
            return httpx.Response(200, json=rows)
        if url.path == "/api/models":
            return httpx.Response(200, json=self.repos)
        if url.path.endswith("/tree/main"):
            tree = self.trees.get(url.path.split("/api/models/")[1].removesuffix("/tree/main"), {})
            return httpx.Response(200, json=[{"type": "file", "path": p, "size": int(n * GB)} for p, n in tree.items()])
        if "/manifests/" in url.path and "gemma4" in url.path:
            return httpx.Response(200, json=self.manifest)
        for folder, tasks in self.mteb.items():
            if url.host == "api.github.com" and url.path.endswith(folder):
                return httpx.Response(200, json=[{"name": "rev1", "type": "dir"}])
            if url.host == "raw.githubusercontent.com" and f"/{folder}/rev1/" in url.path:
                task = url.path.rsplit("/", 1)[1].removesuffix(".json")
                return httpx.Response(200, json={"scores": {"test": [{"main_score": tasks[task]}]}}) \
                    if task in tasks else httpx.Response(404)
        return httpx.Response(404)


@pytest.fixture
def box(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("")
    settings = Settings(home=tmp_path / "home", config_path=path)
    settings.watch.models = {}
    store = model_store(tmp_path)
    for name in ("gemma4:26b", "bonsai-2:27b"):
        add_model(store, name, embedding=False, chat_template="{{ messages }}{{ tools }}")
        settings.models[name] = ModelSettings(device="CUDA0")
    host = FakeGpuHost({"gemma4:26b": 12 * GB, "bonsai-2:27b": 9 * GB})
    manager = ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read,
                           ram_reader=lambda: {"total": 128 * GB, "available": 100 * GB})
    lists = Lists()
    manager.watch = Watch(settings, store, manager, transport=httpx.MockTransport(lists), pause=0)
    return settings, manager, host, lists


def check(manager, **kw) -> dict:
    return asyncio.run(manager.watch.run(**kw))


def test_a_check_finds_what_is_better_newer_or_rebuilt(box):
    settings, manager, host, lists = box
    r = check(manager)
    assert [(x["level"], x["model"], x["candidate"]) for x in r["findings"]] == [
        ("update", "gemma4:26b", "gemma4:26b"),
        ("better", "gemma4:26b", "maker/Newstar-3-26B-GGUF"),  # not the copies, not the fine-tune
        ("look", "bonsai-2:27b", "prism/Ternary-Bonsai-2.5-27B-GGUF")]
    better = r["findings"][1]
    assert better["pull"] == "hf.co/maker/Newstar-3-26B-GGUF:Q4_K_M" and better["fit"] == "one GPU"
    assert better["why"] == ["Arena, human votes: 1470 against 1438, beyond the margins"]
    assert [(x["candidate"], x["reason"]) for x in r["held_back"]] == [
        ("maker/Giant-1-900B-GGUF", "too large for these cards at 4 bits or more")]
    assert not any(s["error"] for s in r["sources"].values())
    # Our models are named to nobody but the registry they came from.
    for url in lists.asked:
        assert ("gemma4" not in url and "bonsai-2:" not in url) or url.startswith("https://registry.ollama.ai/"), url


def test_what_we_use_decides(box, monkeypatch):
    settings, manager, host, lists = box
    monkeypatch.setattr(manager.reqlog, "usage", lambda since, but="": [
        {"model": "gemma4:26b", "requests": 900, "busy_s": 5000.0, "tools": 0.6, "vision": 0.0, "longest": 60000,
         "tok_s": 40.0}])
    r = check(manager)
    assert {x["model"] for x in r["findings"]} == {"gemma4:26b"}  # bonsai is not used
    lists.repos[0] = lists.repo("maker/Newstar-3-26B-GGUF", "maker/Newstar-3-26B", tools=False)
    lists.repos[1] = lists.repo("copier/Newstar-3-26B-GGUF", "maker/Newstar-3-26B", ctx=32768)
    r = check(manager)
    assert [x["level"] for x in r["findings"]] == ["update"]
    (reason,) = [x["reason"] for x in r["held_back"] if "Newstar" in x["candidate"]]
    assert "context of 32768" in reason or "no tools" in reason


def test_an_architecture_the_engine_does_not_know(box, tmp_path):
    settings, manager, host, lists = box
    root = tmp_path / "engine"
    root.mkdir()
    (root / "libllama.so").write_bytes(b"\x7fELF\0qwen3\0gemma4\0" + b"24llama_model_muse_glimmer\0")
    settings.engine.llama_server = str(root / "llama-server")
    from sallama import engines
    assert engines.knows(root, "qwen3") and engines.knows(root, "muse-glimmer") and not engines.knows(root, "nova")
    lists.repos[:2] = [lists.repo("maker/Newstar-3-26B-GGUF", "maker/Newstar-3-26B", arch="nova")]
    r = check(manager)
    assert "needs an engine update (architecture nova)" in [x["reason"] for x in r["held_back"]]


def test_a_source_that_fails_keeps_its_last_copy_and_is_asked_again_soon(box):
    settings, manager, host, lists = box
    w = manager.watch
    check(manager)
    assert 22 * 3600 < w.next_at - time.time() < 26 * 3600
    lists.down = {"datasets-server"}
    r = check(manager)
    assert "HTTP 503" in r["sources"]["arena"]["error"] and r["sources"]["arena"]["age"] is not None
    assert "better" in [x["level"] for x in r["findings"]]  # from the copy
    assert w.next_at - time.time() < 3700
    lists.down, lists.asked = set(), []
    r = check(manager, everything=False)
    assert not r["sources"]["arena"]["error"]
    assert not any("/api/models?" in u for u in lists.asked)  # only what failed
    # All of it survives a restart.
    again = Watch(settings, manager.store, manager)
    assert again.report()["findings"] == r["findings"] and not again.due(time.time())


def test_dismissed_until_the_next_version(box):
    settings, manager, host, lists = box
    check(manager)
    assert manager.watch.dismiss("2") == ["maker/Newstar-3-26B-GGUF"]
    assert "maker/Newstar-3-26B-GGUF" not in [x["candidate"] for x in check(manager)["findings"]]
    lists.arena.append(("newstar-3.5-26b", 1490))
    lists.repos.append(lists.repo("maker/Newstar-3.5-26B-GGUF", "maker/Newstar-3.5-26B"))
    lists.trees["maker/Newstar-3.5-26B-GGUF"] = {"Newstar-3.5-26B-Q4_K_M.gguf": 12}
    r = check(manager)
    assert "maker/Newstar-3.5-26B-GGUF" in [x["candidate"] for x in r["findings"]] and r["dismissed"] == 1
    assert manager.watch.restore() == 1
    with pytest.raises(ValueError):
        manager.watch.dismiss("99")


def test_speech_counts_only_the_leaderboards_own_measure(box, monkeypatch):
    settings, manager, host, lists = box
    mine = Ours("stt/parakeet", "stt", GB, {key("nvidia/parakeet-tdt-0.6b-v3")})
    monkeypatch.setattr(manager.watch, "ours", lambda: [mine])
    r = check(manager)
    assert [(x["candidate"], x["level"], x["notes"]) for x in r["findings"]] == [
        ("lab/Great-ASR-1B", "look", ["sallama has no worker for it yet"])]
    lists.asr = [("nvidia/parakeet-tdt-0.6b-v3", 7.9), ("openai/whisper-large-v3", 7.4)]
    r = check(manager)
    assert [(x["level"], x["pull"]) for x in r["findings"]] == [("better", "stt/whisper-large-v3")]


def test_embeddings_warn_about_stored_vectors(box, monkeypatch):
    settings, manager, host, lists = box
    monkeypatch.setattr(manager.watch, "ours", lambda: [Ours("small-embed", "embedding", GB, {key("lab/Small-Embed-1")})])
    embedder = {"task": "feature-extraction", "arch": "qwen3"}
    lists.repos = [lists.repo("lab/Small-Embed-1-GGUF", "lab/Small-Embed-1", **embedder),
                   lists.repo("lab/Good-Embed-2-GGUF", "lab/Good-Embed-2", **embedder)]
    tasks = watch.MTEB_TASKS
    lists.mteb = {"lab__Small-Embed-1": dict.fromkeys(tasks, 0.60), "lab__Good-Embed-2": dict.fromkeys(tasks, 0.68)}
    (x,) = check(manager)["findings"]
    assert x["level"] == "look" and x["candidate"] == "lab/Good-Embed-2-GGUF" and "0.680" in x["why"][0]
    assert x["notes"] == ["changing it means computing every stored vector again"]
    lists.mteb["lab__Good-Embed-2"] = dict.fromkeys(tasks, 0.61)
    manager.watch.state["sources"].pop("embeddings")
    assert check(manager)["findings"] == []  # not enough of a difference


def test_a_refusal_halfway_keeps_what_was_read():
    asked = []

    def github(request):
        if request.url.host == "raw.githubusercontent.com":
            return httpx.Response(200, json={"scores": {"test": [{"main_score": 0.5}]}})
        asked.append(request.url.path)
        return httpx.Response(200, json=[{"name": "rev1", "type": "dir"}]) if len(asked) < 3 else httpx.Response(403)

    async def go(known):
        async with httpx.AsyncClient(transport=httpx.MockTransport(github)) as client:
            return await watch.fetch_mteb(watch.Fetcher(client, 0), ["a/one", "a/two", "a/three"], known)

    got = asyncio.run(go({}))
    assert list(got) == ["a/one", "a/two"] and len(got["a/one"]["tasks"]) == len(watch.MTEB_TASKS)
    with pytest.raises(RuntimeError, match="60 questions"):
        asyncio.run(go(got))  # nothing new: a failure, and the copy we have stays


def test_off_asks_nobody(box):
    settings, manager, host, lists = box
    settings.config_path.write_text("watch: off\n")
    settings.apply(load_settings(settings.config_path))
    assert not manager.watch.due(time.time() + 1e6)
    with pytest.raises(ValueError):
        check(manager)
    assert lists.asked == []


# ── samples and trials ───────────────────────────────────────────────────────

def test_samples_only_if_asked_and_only_the_last(box):
    settings, manager, host, lists = box

    def request(text, client="app", ok=True):
        async def go():
            body = {"messages": [{"role": "user", "content": text}], "stream": True, "model": "gemma4:26b"}
            token = current_request.set(RequestInfo(client=client, needs={"body": body}))
            manager._log_event(Event(time.time(), "gemma4:26b", "request", ok=ok))
            current_request.reset(token)
            await asyncio.gather(*manager._tasks)
        asyncio.run(go())

    request("before")
    assert not manager.samples.path.exists()
    settings.watch.samples = 2
    for text in ("one", "two", "three"):
        request(text)
    request("failed", ok=False)
    request("a trial's", client=trial.OURS)
    request("x" * trial.MAX_BODY)
    kept = manager.samples.read()
    assert [s["body"]["messages"][0]["content"] for s in kept] == ["two", "three"]
    assert set(kept[0]["body"]) == {"messages"}
    assert stat.S_IMODE(manager.samples.path.stat().st_mode) == 0o600
    assert manager.samples.clear() == 2 and not manager.samples.path.exists()


RIGHT = {"47 * 83": "2611", "14:35": "143", "Anna": "Anna", "Python": "9", "Rossi": '```json\n{"name": "Marta Rossi", '
         '"city": "Turin", "amount": 249.50}\n```', "prime": "2;3;5;7", "vuoto": "Pieno.", "6 times 7": "**42**"}


def answers(model: str, body: dict) -> dict:
    text = body["messages"][-1]["content"]
    message = {"content": next((a for q, a in RIGHT.items() if q in text), "hello")}
    if "chairs are in room" in text:
        message = {"content": "37 chairs" if model != "bad" else "12"}
        message["content"] = str((187 * 7919) % 97) if model == "gemma4:26b" else "1000"
    if "weather" in text:
        message = {"content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]}
    return {"choices": [{"message": message}],
            "timings": {"prompt_n": 100, "prompt_ms": 50.0, "predicted_n": 40, "predicted_ms": 1000.0}}


def test_a_trial_asks_both_the_same_and_writes_it_down(box, monkeypatch):
    settings, manager, host, lists = box
    settings.watch.samples = 5
    manager.samples.add("gemma4:26b", {"messages": [{"role": "user", "content": "my own question"}]}, 5)
    engine = manager._engine_factory

    def factory(spec):
        e = engine(spec)

        async def request(path, body, *a, **k):
            info = current_request.get()
            assert info.client == trial.OURS and info.header == "batch" and info.no_substitute
            return answers(body["model"], body)

        e.request = request
        return e

    manager._engine_factory = factory

    async def go():
        return [e async for e in manager.trial.run("bonsai-2:27b", "gemma4:26b")]

    events = asyncio.run(go())
    r = events[-1]["result"]
    assert r["ours"]["right"] == r["ours"]["asked"] == len(trial.QUESTIONS)
    assert r["candidate"]["wrong"] == ["long text"]
    assert r["ours"]["write_tok_s"] == 40.0 and r["ours"]["read_tok_s"] == 2000.0
    assert r["ours"]["vram"] == 12 * GB and r["candidate"]["vram"] == 9 * GB
    assert r["candidate"]["sound"] == r["candidate"]["samples"] == 1
    with open(r["file"]) as f:
        text = f.read()
    assert "my own question" in text and "WRONG" in text
    assert manager.running() == []  # neither was loaded before
    with pytest.raises(ValueError):
        asyncio.run(anext(manager.trial.run("gemma4:26b", "gemma4:26b")))
    assert not manager.trial.running


def test_the_form_of_an_answer():
    tools = {"messages": [], "tools": [{"function": {"name": "f"}}]}
    call = {"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}}
    assert trial.sound(tools, call) and not trial.sound({"messages": []}, call)
    as_json = {"messages": [], "response_format": {"type": "json_object"}}
    assert trial.sound(as_json, {"message": {"content": '{"a": 1}'}})
    assert not trial.sound(as_json, {"message": {"content": "sure! here"}})
    assert not trial.sound({"messages": []}, {"message": {"content": " "}})
    assert trial._shown({"message": {"content": ""}, "end": "length"}) == "(cut off: out of tokens, still thinking)"


def test_one_slow_answer_does_not_set_the_speed():
    rows = [{"read": (20, 9000.0), "written": (10, 5000.0)}, {"read": (4000, 1000.0), "written": (100, 1000.0)},
            {"read": (30, 10.0), "written": (100, 1000.0)}, {"error": "x"}]
    assert trial._speed(rows, "read") == 4000.0 and trial._speed(rows, "written") == 100.0
    assert trial._speed([], "read") is None


# ── interfaces ───────────────────────────────────────────────────────────────

def test_admin_cli_and_metrics(box, monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from sallama import cli
    from sallama.metrics import render

    settings, manager, host, lists = box
    with TestClient(create_admin_app(settings, manager.store, manager)) as client:
        class Fake:
            http = client

            def __init__(self, _settings):
                pass

            def call(self, method, path, **kw):
                resp = client.request(method, path, **kw)
                assert resp.status_code < 400, resp.text
                return resp.json()

        monkeypatch.setattr(cli, "AdminClient", Fake)

        def sallama(*argv):
            monkeypatch.setattr(cli, "load_settings", lambda *a, **k: settings)
            assert cli.main(list(argv)) == 0
            return capsys.readouterr().out

        assert "not checked yet" in sallama("watch")
        out = sallama("watch", "run")
        assert "2. BETTER: maker/Newstar-3-26B-GGUF for gemma4:26b" in out and "one GPU  (new)" in out
        assert "sallama pull hf.co/maker/Newstar-3-26B-GGUF:Q4_K_M" in out
        assert "maker/Giant-1-900B-GGUF for gemma4:26b: too large" in out
        text = render(manager, [], {})
        assert 'sallama_better_models{level="better"} 1' in text
        assert "Newstar" in sallama("watch", "dismiss", "2")
        assert "BETTER" not in sallama("watch")
        assert "1 shown again" in sallama("watch", "restore")
        assert "last 20 chat requests" in sallama("watch", "samples", "20")
        assert settings.watch.samples == 20
        manager.samples.add("gemma4:26b", {"messages": []}, 20)
        assert "1 deleted" in sallama("watch", "samples", "0")
        assert "off" in sallama("watch", "off") and settings.watch.enabled is False
        assert "sallama watch on" in sallama("watch")
        assert "sallama_better_models" not in render(manager, [], {})
        assert client.post("/admin/watch/run").status_code == 400
        assert client.post("/admin/watch/trial", json={"model": "nowhere"}).status_code == 400
        assert client.post("/admin/watch/set", json={"key": "models", "value": 1}).status_code == 400
    assert load_settings(settings.config_path).watch.enabled is False


def test_tui_watch_tab(box, monkeypatch):
    from textual.widgets import TabbedContent

    from sallama.tui import Confirm, SallamaTop

    settings, manager, host, lists = box
    monkeypatch.setattr("sallama.admin.gpu_status", host.read)
    transport = httpx.ASGITransport(app=create_admin_app(settings, manager.store, manager))

    async def go():
        app = SallamaTop(settings, transport=transport)
        async with app.run_test(size=(160, 40)) as pilot:
            async def until(cond, what, timeout=30.0):
                deadline = asyncio.get_running_loop().time() + timeout
                while not cond():
                    assert asyncio.get_running_loop().time() < deadline, f"timed out: {what}"
                    await pilot.pause(0.05)

            await pilot.press("7")
            await until(lambda: app.query_one(TabbedContent).active == "watch", "tab")
            await pilot.press("c")
            found = app.query_one("#found")
            await until(lambda: found.row_count == 3 and app.query_one("#held").row_count == 1, "tables filled")
            found.focus()
            found.move_cursor(row=1)
            await until(lambda: "human votes" in str(app.query_one("#found_why").render()), "why")
            await pilot.press("p")
            await until(lambda: isinstance(app.screen, Confirm), "asks before pulling")
            await pilot.press("escape")
            await until(lambda: not isinstance(app.screen, Confirm), "closed")
            await pilot.press("i")
            await until(lambda: found.row_count == 2, "dismissed")

    asyncio.run(go())
    assert len(manager.watch.state["dismissed"]) == 1


def test_usage_leaves_trials_out(tmp_path):
    db = RequestLog(tmp_path / "r.db", 30)
    db.open()
    assert db.usage(0, but=trial.OURS) == []
