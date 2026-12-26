"""Speech models (M4): manifests, model names, scheduling, audio endpoints."""

from __future__ import annotations

import json
import struct
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from sallama import audio, chunks, speech
from sallama.admin import create_admin_app
from sallama.api import create_app
from sallama.config import ModelSettings, Settings, load_settings
from sallama.engine import ModelSpec
from sallama.manager import ModelManager
from sallama.names import ModelName
from sallama.store import ModelNotFound

from helpers import add_model, model_store

RESULT = {
    "text": "hello world", "duration": 1.5, "language": "",
    "word_timestamps": [{"word": "hello", "start": 0.1, "end": 0.5, "start_offset": 1},
                        {"word": "world", "start": 0.6, "end": 1.0}],
    "segment_timestamps": [{"segment": "hello world", "start": 0.1, "end": 1.0}],
    "char_timestamps": [{"char": ["h"], "start": 0.1, "end": 0.12}],
}


class FakeWorker:
    """Stands in for speech_worker.py."""

    instances: list["FakeWorker"] = []

    def __init__(self, spec: ModelSpec):
        self.spec, self.alive, self.pid = spec, False, None
        self.loaded_at = self.load_seconds = 0.0
        self.calls: list[tuple] = []
        FakeWorker.instances.append(self)

    async def start(self):
        self.alive, self.loaded_at, self.load_seconds = True, time.time(), 0.2

    async def stop(self):
        self.alive = False

    async def call(self, path, *, content=None, json_body=None, params=None, timeout=0):
        self.calls.append((path, content, json_body, params))
        req = httpx.Request("POST", "http://worker" + path)
        if path == "/transcribe":
            return httpx.Response(200, json={**RESULT, "language": (params or {}).get("language", "")}, request=req)
        if path == "/speech":
            return httpx.Response(200, content=_wav(), request=req)
        if path == "/diarize":
            return httpx.Response(200, json={"turns": [{"speaker": "SPEAKER_00", "start": 0, "end": 1}],
                                             "model": "nvidia/diar_sortformer_4spk-v1"}, request=req)
        if path == "/voiceprint":
            n = len(params["lengths"].split(","))
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * n, "dim": 2, "model": "titanet"},
                                  request=req)
        raise AssertionError(path)


def _wav() -> bytes:
    """A valid 24 kHz mono WAV of 100 ms silence."""
    frames = 2400
    data = b"\x00\x00" * frames
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16) + b"data" + struct.pack("<I", len(data)) + data)


def _install(store, *names):
    for name in names:
        found = speech.catalog_entry(name)
        assert found is not None, name
        speech.write_manifest(store, *found)


PCM_1S = b"\x01\x00" * chunks.SAMPLE_RATE  # one second of 16 kHz mono s16le


@pytest.fixture(autouse=True)
def fake_decode(monkeypatch):
    """No ffmpeg in unit tests: every upload "decodes" to 1.5 s (or the length in its name)."""
    async def decode(data):
        if data.startswith(b"SECONDS="):
            return PCM_1S * int(data[8:].decode())
        return PCM_1S + PCM_1S[: len(PCM_1S) // 2]

    async def silences(pcm, **kw):
        return []

    monkeypatch.setattr(chunks, "decode", decode)
    monkeypatch.setattr(chunks, "silences", silences)


@pytest.fixture
def setup(tmp_path):
    FakeWorker.instances.clear()
    settings = Settings(home=tmp_path)
    store = model_store(tmp_path)
    _install(store, "stt/parakeet-tdt-0.6b-v3", "stt/whisper-large-v3", "tts/kokoro", "diarize/nemotron-3",
             "voiceprint/titanet-large")
    add_model(store, "qwen3-embedding:0.6b")
    manager = ModelManager(settings, store, engine_factory=FakeWorker)
    return settings, store, manager


@pytest.fixture
def client(setup):
    settings, store, manager = setup
    with TestClient(create_app(settings, store, manager)) as c:
        yield c


# ── store and names ──────────────────────────────────────────────────────────

def test_catalog_names():
    assert speech.catalog_entry("stt/parakeet-tdt-0.6b-v3")[1]["backend"] == "nemo"
    assert speech.catalog_entry("stt/parakeet-tdt-0.6b-v3:latest") is not None
    assert speech.catalog_entry("gemma4:26b") is None
    assert speech.catalog_entry("hf.co/stt/parakeet-tdt-0.6b-v3") is None
    assert all(e["family"] in speech.FAMILIES for e in speech.CATALOG.values())


def test_manifest_has_no_weights_and_is_listed(setup):
    _, store, manager = setup
    model = store.get("tts/kokoro")
    assert speech.is_speech(model) and model.size == 0 and model.layers == []
    assert speech.config(store, model)["model"] == "hexgrad/Kokoro-82M"
    assert manager.kind(model) == "tts"
    assert manager.weight_files(model) == []
    assert not speech.is_speech(store.get("qwen3-embedding:0.6b"))
    assert len(speech.installed(store, "stt")) == 2


def test_resolve_by_store_name_hf_id_and_openai_alias(setup):
    _, store, _ = setup
    assert speech.resolve(store, "stt/whisper-large-v3", "stt").name.repo == "whisper-large-v3"
    assert speech.resolve(store, "nvidia/parakeet-tdt-0.6b-v3", "stt").name.repo == "parakeet-tdt-0.6b-v3"
    assert speech.resolve(store, "large-v3", "stt").name.repo == "whisper-large-v3"
    # OpenAI names and empty: the configured default, else the first installed.
    assert speech.resolve(store, "whisper-1", "stt").name.repo == "parakeet-tdt-0.6b-v3"
    assert speech.resolve(store, "", "stt", {"stt": "stt/whisper-large-v3"}).name.repo == "whisper-large-v3"
    assert speech.resolve(store, "tts-1", "tts").name.repo == "kokoro"
    with pytest.raises(ModelNotFound):
        speech.resolve(store, "stt/nope", "stt")
    with pytest.raises(ModelNotFound):  # right name, wrong family
        speech.resolve(store, "tts/kokoro", "stt")


def test_spec_uses_speech_defaults(setup):
    settings, store, manager = setup
    spec = manager.spec(store.get("stt/parakeet-tdt-0.6b-v3"))
    assert (spec.kind, spec.backend, spec.source) == ("stt", "nemo", "nvidia/parakeet-tdt-0.6b-v3")
    assert spec.device == "CUDA1" and spec.parallel == 1 and spec.slot_dir is None and not spec.own_slots
    ms = manager.model_settings(store.get("tts/kokoro"))
    assert ms.priority == "speech" and ms.keep_alive == 600.0
    gpus = [{"index": 0, "total": 16 * 10**9}, {"index": 1, "total": 16 * 10**9}]
    assert manager.estimate(store.get("tts/kokoro"), manager.spec(store.get("tts/kokoro")), gpus) == \
        {1: int(1.5 * 10**9)}


def test_speech_settings_from_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("speech:\n  python: /opt/py/bin/python\n  env:\n    HF_HUB_CACHE: /x\n"
                    "  defaults:\n    stt: stt/whisper-large-v3\n"
                    "speech_defaults:\n  device: CUDA0\n  keep_alive: 5m\n")
    s = load_settings(path)
    assert s.speech.python == "/opt/py/bin/python" and s.speech.env == {"HF_HUB_CACHE": "/x"}
    assert s.speech.defaults == {"stt": "stt/whisper-large-v3"}
    ms = s.model_settings("stt/x", "stt")
    assert ms.device == "CUDA0" and ms.keep_alive == 300


def test_worker_argv_and_env(tmp_path):
    from sallama.speech import SpeechWorker

    settings = Settings(home=tmp_path)
    settings.speech.python = "/py"
    settings.speech.env = {"HF_HUB_CACHE": "/cache"}
    spec = ModelSpec(name="stt/p:latest", kind="stt", weights=tmp_path, ctx_size=0, device="CUDA1",
                     backend="nemo", source="nvidia/parakeet-tdt-0.6b-v3")
    w = SpeechWorker(spec, settings, tmp_path)
    argv = w.argv(1234)
    assert argv[:2] == ["/py", "-P"] and argv[2].endswith("speech_worker.py")
    assert argv[argv.index("--family") + 1] == "stt" and argv[argv.index("--device") + 1] == "cuda"
    env = w.env()
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HF_HUB_CACHE"] == "/cache"
    cpu = SpeechWorker(ModelSpec(name="x", kind="tts", weights=tmp_path, ctx_size=0, device="cpu",
                                 backend="kokoro", source="k"), settings, tmp_path)
    assert cpu.argv(1)[-1] == "cpu" and cpu.env()["CUDA_VISIBLE_DEVICES"] == ""
    oom = w.load_failed(1, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert type(oom).__name__ == "OutOfMemory"


# ── endpoints ────────────────────────────────────────────────────────────────

def test_transcription_formats(client):
    files = {"file": ("a.mp3", b"ID3fake", "audio/mpeg")}
    r = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-1"})
    assert r.status_code == 200
    assert r.json() == {"text": "hello world", "duration": 1.5, "usage": {"type": "duration", "seconds": 2}}
    worker = FakeWorker.instances[-1]
    path, content, _, params = worker.calls[-1]
    assert path == "/transcribe" and content[:4] == b"RIFF" and params["suffix"] == ".wav"
    assert r.headers["X-Sallama-Device"] == "CUDA1"
    assert worker.spec.name == "stt/parakeet-tdt-0.6b-v3:latest"

    r = client.post("/v1/audio/transcriptions", files=files, data={
        "model": "stt/whisper-large-v3", "response_format": "verbose_json", "language": "it",
        "timestamp_granularities[]": ["word", "segment", "char"]})
    body = r.json()
    assert body["language"] == "it" and body["model"] == "stt/whisper-large-v3:latest"
    assert body["words"] == [{"word": "hello", "start": 0.1, "end": 0.5}, {"word": "world", "start": 0.6, "end": 1.0}]
    assert body["segments"][0]["text"] == "hello world" and body["chars"][0]["char"] == ["h"]

    r = client.post("/v1/audio/transcriptions", files=files, data={"response_format": "verbose_json"})
    assert "segments" in r.json() and "words" not in r.json()  # OpenAI's default granularity

    r = client.post("/v1/audio/transcriptions", files=files, data={"response_format": "srt"})
    assert r.text.startswith("1\n00:00:00,100 --> 00:00:01,000\nhello world")
    r = client.post("/v1/audio/transcriptions", files=files, data={"response_format": "text"})
    assert r.text == "hello world"


def test_transcription_errors(client):
    r = client.post("/v1/audio/transcriptions", data={"model": "whisper-1"})
    assert r.status_code == 400 and "file" in r.json()["error"]["message"]
    files = {"file": ("a.wav", b"x", "audio/wav")}
    r = client.post("/v1/audio/transcriptions", files=files, data={"model": "stt/nope"})
    assert r.status_code == 404
    r = client.post("/v1/audio/transcriptions", files=files, data={"response_format": "xml"})
    assert r.status_code == 400


def test_speech_endpoint(client):
    r = client.post("/v1/audio/speech", json={"model": "tts-1", "input": "Hi", "voice": "if_sara",
                                              "response_format": "wav", "language": "it"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    _, _, req, _ = FakeWorker.instances[-1].calls[-1]
    assert req == {"input": "Hi", "voice": "if_sara", "speed": 1.0, "language": "it"}
    assert client.post("/v1/audio/speech", json={"input": " "}).status_code == 400
    assert client.post("/v1/audio/speech", json={"input": "x", "speed": 9}).status_code == 400
    assert client.post("/v1/audio/speech", json={"input": "x", "response_format": "midi"}).status_code == 400


def test_speech_endpoint_passes_secondary_language(client):
    r = client.post("/v1/audio/speech", json={"input": "Il deploy", "voice": "if_sara", "response_format": "wav",
                                              "language": "it", "secondary_language": "en",
                                              "secondary_terms": ["code"], "native_terms": ["deploy"]})
    assert r.status_code == 200
    _, _, req, _ = FakeWorker.instances[-1].calls[-1]
    assert req["secondary_language"] == "en"
    assert req["secondary_terms"] == ["code"] and req["native_terms"] == ["deploy"]


def test_kokoro_worker_forwards_secondary_language_only_when_set():
    from sallama.speech_worker import TTS

    calls = []

    class Engine:
        voice = "af_heart"

        def _resolve_voice(self, v):
            return v

        def synthesize(self, text, **kw):
            calls.append(kw)
            return b"RIFF"

    tts = TTS.__new__(TTS)
    tts.engine = Engine()
    tts.speech("Il deploy", "if_sara", 1.0, None, "en")
    tts.speech("Ciao", "if_sara", 1.0, None)
    tts.speech("Il code", "if_sara", 1.0, None, "en", ["code"], ["deploy"])
    assert calls[0] == {"speed": 1.0, "language_id": "i", "voice": "if_sara", "secondary_language": "en"}
    assert "secondary_language" not in calls[1]
    assert calls[2]["secondary_terms"] == ["code"] and calls[2]["native_terms"] == ["deploy"]


def test_speech_endpoint_mp3(client):
    pytest.importorskip("shutil").which("ffmpeg") or pytest.skip("no ffmpeg")
    r = client.post("/v1/audio/speech", json={"input": "Hi"})  # OpenAI's default format is mp3
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and len(r.content) > 0


def test_diarize_and_voiceprints(client):
    r = client.post("/v1/audio/diarize", files={"file": ("m.wav", b"RIFF", "audio/wav")})
    assert r.json()["turns"] == [{"speaker": "SPEAKER_00", "start": 0, "end": 1}]
    assert r.json()["model"] == "diarize/nemotron-3:latest"
    pcm = struct.pack("<6f", *([0.1] * 6))
    r = client.post("/v1/audio/voiceprints?lengths=2,4&sample_rate=16000", content=pcm)
    assert r.json()["dim"] == 2 and len(r.json()["embeddings"]) == 2
    _, content, _, params = FakeWorker.instances[-1].calls[-1]
    assert content == pcm and params == {"sample_rate": "16000", "lengths": "2,4"}
    assert client.post("/v1/audio/voiceprints", content=b"abc").status_code == 400


def test_speech_models_in_tags_and_show(client):
    names = {m["name"] for m in client.get("/api/tags").json()["models"]}
    assert "stt/parakeet-tdt-0.6b-v3:latest" in names
    show = client.post("/api/show", json={"model": "tts/kokoro"}).json()
    assert show["capabilities"] == ["tts"] and show["details"]["format"] == "speech"
    assert show["model_info"]["speech.model"] == "hexgrad/Kokoro-82M"


def test_speech_requests_use_speech_class_and_unload(setup):
    settings, store, manager = setup
    with TestClient(create_app(settings, store, manager)) as c:
        c.post("/v1/audio/speech", json={"input": "Hi", "response_format": "wav"})
        assert manager.stats.events[-1].priority == "speech"
        assert [l.model.name.display for l in manager.running()] == ["tts/kokoro:latest"]
        assert c.request("DELETE", "/api/delete", json={"model": "tts/kokoro"}).status_code == 200
        assert manager.running() == []
    with pytest.raises(ModelNotFound):
        store.get("tts/kokoro")


def test_openai_transcription_shapes():
    out = audio.openai_transcription(RESULT, "verbose_json", {"word"})
    assert "segments" not in out and len(out["words"]) == 2
    assert audio.subtitles([{"start": 3661.5, "end": 3662, "text": " x "}], vtt=True) == \
        "WEBVTT\n\n01:01:01.500 --> 01:01:02.000\nx\n"


def test_pull_speech_model(tmp_path, monkeypatch):
    """pull runs the worker's --download, then writes the manifest."""
    import asyncio

    from sallama.pull import pull

    store = model_store(tmp_path)
    seen = []

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"downloaded", b""

    async def fake_exec(*argv, **kw):
        seen.append(argv)
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    class SS:
        python, env = "/py", {"HF_HUB_CACHE": "/c"}

    async def run():
        return [e async for e in pull(store, "voiceprint/titanet-large", speech_settings=SS())]

    events = asyncio.run(run())
    assert events[-1] == {"status": "success"}
    assert "--download" in seen[0] and seen[0][0] == "/py"
    assert speech.is_speech(store.get(ModelName.parse("voiceprint/titanet-large")))
    json.dumps(events)


# ── metrics (M5) ─────────────────────────────────────────────────────────────

def test_metrics_endpoint(setup):
    settings, store, manager = setup
    manager._gpu_reader = lambda: [{"index": 1, "name": "RTX 5060 Ti", "used": 5 * 2**30, "total": 16 * 2**30,
                                    "util": 40, "temp": 41, "pids": {}}]
    with TestClient(create_app(settings, store, manager)) as c:
        c.post("/v1/audio/speech", json={"input": "Hi", "response_format": "wav"})
        c.post("/v1/audio/speech", json={"input": "Hi", "response_format": "wav"})
        manager.stats.request("chat:x", seconds=0.3, prompt_tokens=100, cached_tokens=90, gen_tokens=50,
                              gen_ms=500, priority="interactive")
        manager.stats.unload("chat:x", "evicted for gemma4:26b")
        text = c.get("/metrics").text
    lines = text.splitlines()
    assert 'sallama_requests_total{model="tts/kokoro:latest",priority="speech",status="ok"} 2' in lines
    assert 'sallama_cached_tokens_total{model="chat:x"} 90' in lines
    assert 'sallama_generation_seconds_total{model="chat:x"} 0.5' in lines
    assert 'sallama_model_unloads_total{model="chat:x",reason="evicted"} 1' in lines
    assert 'sallama_model_loads_total{model="tts/kokoro:latest",status="ok"} 1' in lines
    assert 'sallama_model_loaded{model="tts/kokoro:latest",kind="tts",device="CUDA1"} 1' in lines
    assert 'sallama_request_duration_seconds_count{model="tts/kokoro:latest"} 2' in lines
    assert any(l.startswith('sallama_request_duration_seconds_bucket{model="tts/kokoro:latest",le="+Inf"} 2')
               for l in lines)
    assert 'sallama_gpu_utilization_ratio{gpu="1"} 0.4' in lines
    # Every sample line parses as name{labels} value.
    import re
    for line in lines:
        if line and not line.startswith("#"):
            assert re.fullmatch(r'sallama_[a-z_]+(\{[^}]*\})? [-0-9.e+]+', line), line


def test_show_command(setup, capsys, monkeypatch):
    from sallama import cli

    settings, store, _ = setup
    monkeypatch.setattr(cli, "load_settings", lambda path=None: settings)
    assert cli.main(["show", "tts/kokoro"]) == 0
    out = capsys.readouterr().out
    assert "hexgrad/Kokoro-82M" in out and "speech" in out and "10m" in out
    assert cli.main(["show", "qwen3-embedding:0.6b", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["kind"] == "embedding" and info["trained context"] == 32768
    assert cli.main(["show", "qwen3-embedding:0.6b", "--parameters"]) == 0
    assert json.loads(capsys.readouterr().out)["temperature"] == 0.6
    assert cli.main(["show", "missing:1"]) == 1


# ── placement (M4b) ──────────────────────────────────────────────────────────

PARAKEET = "stt/parakeet-tdt-0.6b-v3:latest"


def _devices(manager):
    return sorted((l.key, l.spec.device) for l in manager.running())


def test_device_from_header_field_and_config(setup):
    from sallama.config import ModelSettings

    settings, store, manager = setup
    files = {"file": ("a.wav", b"x", "audio/wav")}
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/transcriptions", files=files, headers={"X-Sallama-Device": "cpu"})
        assert r.status_code == 200 and r.headers["X-Sallama-Device"] == "cpu"
        r = c.post("/v1/audio/transcriptions", files=files, data={"device": "cuda:0"},
                   headers={"X-Sallama-Device": "cpu"})  # the field wins over the header
        assert r.headers["X-Sallama-Device"] == "CUDA0"
        r = c.post("/v1/audio/transcriptions", files=files, data={"device": "CUDA1"})  # = default instance
        assert r.headers["X-Sallama-Device"] == "CUDA1"
        assert _devices(manager) == [(PARAKEET, "CUDA1"), (PARAKEET + "@CUDA0", "CUDA0"),
                                     (PARAKEET + "@cpu", "cpu")]
        assert c.post("/v1/audio/transcriptions", files=files, data={"device": "tpu"}).status_code == 400
        # The model's own device in the config wins over the client.
        settings.models[PARAKEET] = ModelSettings(device="cpu")
        r = c.post("/v1/audio/transcriptions", files=files, data={"device": "CUDA0"})
        assert r.headers["X-Sallama-Device"] == "cpu"
        del settings.models[PARAKEET]
        settings.speech.client_device = False
        r = c.post("/v1/audio/transcriptions", files=files, headers={"X-Sallama-Device": "cpu"})
        assert r.headers["X-Sallama-Device"] == "CUDA1"
        # Unloading the model stops all of its instances.
        assert c.request("DELETE", "/api/delete", json={"model": "stt/parakeet-tdt-0.6b-v3"}).status_code == 200
        assert all(not k.startswith(PARAKEET) for k, _ in _devices(manager))


def test_instance_keys():
    from sallama.manager import instance_key, split_key

    assert instance_key("stt/p:latest", None) == "stt/p:latest"
    assert split_key("stt/p:latest@cpu") == ("stt/p:latest", "cpu")
    assert split_key("stt/p:latest@CUDA1") == ("stt/p:latest", "CUDA1")
    assert split_key("user@host/model:latest") == ("user@host/model:latest", None)
    assert speech.normalize_device("GPU1") == "CUDA1" and speech.normalize_device("") == "auto"
    assert speech.normalize_device("CUDA0,CUDA1") == "gpu"
    with pytest.raises(ValueError):
        speech.normalize_device("npu")


class OOMWorker(FakeWorker):
    """Runs out of GPU memory on every GPU; fine on the CPU."""

    async def call(self, path, **kw):
        from sallama.engine import OutOfMemory

        if (self.spec.device or "").lower() != "cpu":
            self.calls.append((path, None, None, None))
            raise OutOfMemory(f"{self.spec.name}: CUDA out of memory")
        return await super().call(path, **kw)


def test_out_of_memory_moves_to_the_next_device(setup):
    settings, store, _ = setup
    manager = ModelManager(settings, store, engine_factory=OOMWorker)
    files = {"file": ("a.wav", b"x", "audio/wav")}
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/transcriptions", files=files)
        assert r.status_code == 200 and r.headers["X-Sallama-Device"] == "cpu"
        assert manager.speech_counters["oom_retry"] == 2  # CUDA1, then CUDA0, then the CPU
        assert manager.speech_counters["cpu_fallback"] == 1
        events = [(e.model, e.reason, e.device) for e in manager.congestion.recent]
        assert [r for _, r, _ in events] == ["work_oom", "work_oom", "cpu_fallback"]  # M6: recorded with cause
        assert events[-1][2] == "cpu" and "GPUs tried" in manager.congestion.recent[-1].detail
        settings.speech.cpu_fallback = False
        r = c.post("/v1/audio/transcriptions", files=files)
        assert r.status_code >= 500 and "out of memory" in r.text
        r = c.post("/v1/audio/transcriptions", files=files, headers={"X-Sallama-Device": "gpu"})
        assert r.status_code >= 500


def _gpus(free1: float, free0: float = 2.0):
    gb = 10**9
    return [{"index": 0, "used": int((16 - free0) * gb), "total": 16 * gb, "pids": {}},
            {"index": 1, "used": int((16 - free1) * gb), "total": 16 * gb, "pids": {}}]


def test_work_memory_decides_the_placement(setup):
    import asyncio

    settings, store, manager = setup
    model = store.get("stt/parakeet-tdt-0.6b-v3")
    readings = {"now": _gpus(free1=12)}
    manager._gpu_reader = lambda: readings["now"]

    def options(seconds, requested="auto"):
        return asyncio.run(manager.speech_options(model, seconds, requested))

    assert options(60) == [None, "CUDA0", "cpu"]  # nothing measured: default first, the CPU last
    manager.record_work(PARAKEET, 60, int(0.5e9))  # 0.5 GB for a minute of audio
    assert manager.work_need(PARAKEET, 60) == int(0.5e9 * 1.25)
    assert manager.work_need(PARAKEET, 1200) == int(0.5e9 / 60 * 1200 * 1.25)
    # 20 minutes needs 12.5 GB: GPU1 has 12 free (and the weights to load), GPU0 2.
    assert options(1200) == ["cpu", None, "CUDA0"]
    readings["now"] = _gpus(free1=4, free0=16)
    assert options(300)[0] == "CUDA0"  # 3.1 GB + 3 GB weights fit only on GPU0
    assert options(300, "gpu") == ["CUDA0", None]
    assert options(300, "cpu") == ["cpu"]
    assert asyncio.run(manager.speech_options(model, 300, "gpu", only_fitting=True)) == ["CUDA0"]
    # Saved for the next start.
    assert ModelManager(settings, store, engine_factory=FakeWorker).work_need(PARAKEET, 60) == int(0.5e9 * 1.25)


def test_work_memory_has_a_fixed_part(setup):
    """Short clips do not set the rate for long ones (parakeet, 2026-12-24:
    90 MB for 2.8 s made 12 GB for 5 minutes)."""
    from sallama.manager import fit_work

    mb = 10**6
    clips = [(3.2, 44 * mb), (6.4, 44 * mb), (8.1, 54 * mb), (10.8, 73 * mb), (12.9, 86 * mb), (2.8, 90 * mb)]
    assert all(fit_work(clips, s) >= b for s, b in clips)  # covers what was seen
    assert fit_work(clips, 5) < 130 * mb
    assert 1 * 10**9 < fit_work(clips, 300) < 4 * 10**9
    assert fit_work(clips, 60) < fit_work(clips, 120) < fit_work(clips, 300)
    assert fit_work([], 5) is None and fit_work([(60, mb)], 30) == mb
    assert fit_work([(10, 5 * mb), (100, 100 * mb)], 10) >= 5 * mb  # the line would start below zero


def test_out_of_memory_is_a_bound_not_a_measurement(setup):
    settings, store, manager = setup
    gb = 10**9
    manager.record_work(PARAKEET, 60, gb // 2)
    for _ in range(5):  # failing again and again teaches the same thing
        manager.record_work(PARAKEET, 1488, 12 * gb, oom=True)
    assert manager.work_need(PARAKEET, 1488) == int(gb / 2 * 1488 / 60 * 1.25)
    assert manager.work_need(PARAKEET, 60) == int(gb / 2 * 1.25)  # shorter audio: not concerned
    manager.record_work(PARAKEET, 100, 12 * gb, oom=True)
    assert manager.work_need(PARAKEET, 200) == 12 * gb + 1
    manager.record_work(PARAKEET, 200, 2 * gb)  # it fitted in less: the failures had another cause
    assert manager.work_need(PARAKEET, 200) < 3 * gb
    manager.work[PARAKEET] = [[100, 12 * gb, 0]]  # long ago
    assert manager.work_need(PARAKEET, 200) is None
    assert ModelManager(settings, store, engine_factory=FakeWorker).work[PARAKEET]


def test_measurements_larger_than_the_cards_are_dropped(setup):
    import asyncio

    settings, store, manager = setup
    manager._gpu_reader = lambda: _gpus(free1=12)
    manager.work[PARAKEET] = [[9.55, 40_000_000], [1488.0, 22 * 10**9], [1488.0, 27 * 10**9]]
    asyncio.run(manager.speech_options(store.get("stt/parakeet-tdt-0.6b-v3"), 120))
    assert manager.work[PARAKEET] == [[9.55, 40_000_000]]


def test_a_pin_holds_only_the_default_instance(setup):
    settings, store, manager = setup
    settings.models[PARAKEET] = ModelSettings(pin=True)
    files = {"file": ("a.wav", b"x", "audio/wav")}
    with TestClient(create_app(settings, store, manager)) as c:
        for headers in ({}, {"X-Sallama-Device": "cpu"}):
            assert c.post("/v1/audio/transcriptions", files=files, headers=headers).status_code == 200
        keep = {k: item.keep_alive for k, item in manager._loaded.items()}
        assert keep[PARAKEET] == -1 and keep[f"{PARAKEET}@cpu"] == 600
        admin = TestClient(create_admin_app(settings, store, manager))
        assert admin.post("/admin/config/reload").status_code == 200  # sets keep_alive again
        assert manager._loaded[f"{PARAKEET}@cpu"].keep_alive > 0


def test_worker_reports_work(setup):
    settings, store, manager = setup

    class Measured(FakeWorker):
        last_work = (0.0, None)

        async def call(self, path, **kw):
            self.last_work = (1.5, 200_000_000)
            return await super().call(path, **kw)

    manager = ModelManager(settings, store, engine_factory=Measured)
    with TestClient(create_app(settings, store, manager)) as c:
        c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")})
    assert manager.work[PARAKEET] == [[1.5, 200_000_000]]


# ── split transcription (M4b) ────────────────────────────────────────────────

def test_cut_points_prefer_silences():
    log = ("[silencedetect] silence_start: 290.2\n[silencedetect] silence_end: 291.0 | silence_duration: 0.8\n"
           "silence_start: 600\nsilence_end: 601 | silence_duration: 1\n")
    quiet = chunks.parse_silences(log)
    assert quiet == [(290.2, 291.0), (600.0, 601.0)]
    assert chunks.cut_points(1000, 300, quiet) == [290.6, 600.5, 900.5]
    assert chunks.cut_points(1000, 300, [(620, 621)]) == [300, 600, 900]  # 20.5 s away: too far
    assert chunks.cut_points(1000, 300, []) == [300, 600, 900]
    assert chunks.cut_points(320, 300, []) == []  # a 20 s tail joins the last piece
    pcm = PCM_1S * 4
    parts = chunks.slices(pcm, [1.5, 3])
    assert [p[0] for p in parts] == [0, 1.5, 3] and b"".join(p[1] for p in parts) == pcm


def test_merge_moves_timestamps():
    a = {"text": "uno", "duration": 300, "language": "it", "word_timestamps": [{"word": "uno", "start": 1, "end": 2}],
         "segment_timestamps": [{"segment": "uno", "start": 1, "end": 2}], "char_timestamps": []}
    b = {"text": "due", "duration": 200, "language": "it", "word_timestamps": [{"word": "due", "start": 0.5,
                                                                              "end": 1, "start_offset": 6}]}
    out = chunks.merge([(300.0, b), (0.0, a)])
    assert out["text"] == "uno due" and out["duration"] == 500 and out["language"] == "it"
    assert out["word_timestamps"][1] == {"word": "due", "start": 300.5, "end": 301.0, "start_offset": 6}
    assert out["segment_timestamps"] == [{"segment": "uno", "start": 1, "end": 2}]


def test_long_transcription_runs_on_two_gpus(setup):
    settings, store, manager = setup
    manager._gpu_reader = lambda: _gpus(free1=12, free0=12)
    settings.speech.split.min_seconds, settings.speech.split.chunk_seconds = 20, 10
    files = {"file": ("long.wav", b"SECONDS=45", "audio/wav")}
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/transcriptions", files=files, data={"response_format": "verbose_json",
                                                                 "timestamp_granularities[]": "word"})
        assert r.status_code == 200, r.text
        body = r.json()
        extra = next(l for l in manager.running() if l.key.endswith("@CUDA0"))
        assert extra.keep_alive == 60  # a worker loaded for the split leaves soon
    assert r.headers["X-Sallama-Device"] == "CUDA0,CUDA1"
    assert manager.speech_counters["chunks"] == 5  # 10 + 10 + 10 + 10 + 5 s
    assert body["text"] == " ".join(["hello world"] * 5) and body["duration"] == 7.5
    starts = [w["start"] for w in body["words"]]
    assert starts == sorted(starts) and starts[-2] == 40.1
    # One GPU with room: still in pieces, one after the other.
    manager._gpu_reader = lambda: _gpus(free1=12, free0=0.5)
    with TestClient(create_app(settings, store, manager)) as c3:
        r = c3.post("/v1/audio/transcriptions", files=files)
        assert r.status_code == 200 and r.headers["X-Sallama-Device"] == "CUDA1"
    assert manager.speech_counters["chunks"] == 10
    # Short audio, or a device asked for, runs as one request.
    c2 = TestClient(create_app(settings, store, manager))
    with c2:
        c2.post("/v1/audio/transcriptions", files={"file": ("s.wav", b"SECONDS=15", "audio/wav")})
        c2.post("/v1/audio/transcriptions", files=files, data={"device": "CUDA1"})
    assert manager.speech_counters["chunks"] == 10


# ── voice commands (M4b) ─────────────────────────────────────────────────────

def test_command_asr_fields(setup):
    settings, store, manager = setup
    _install(store, "stt/faster-whisper-small")
    assert speech.config(store, store.get("stt/faster-whisper-small"))["backend"] == "fwcommand"

    class Command(FakeWorker):
        async def call(self, path, *, content=None, json_body=None, params=None, timeout=0):
            self.calls.append((path, content, json_body, params))
            return httpx.Response(200, json={"text": "accendi la luce", "language": "it", "language_prob": 0.91,
                                             "duration": 1.5}, request=httpx.Request("POST", "http://w"))

    manager = ModelManager(settings, store, engine_factory=Command)
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/transcriptions", files={"file": ("c.wav", b"x", "audio/wav")},
                   data={"model": "stt/faster-whisper-small", "response_format": "verbose_json",
                         "languages": "it,en", "prompts": '{"it": "luce"}', "prompt": ""},
                   headers={"X-Sallama-Priority": "interactive"})
        assert r.status_code == 200, r.text
        assert [e.priority for e in manager.stats.events if e.kind == "request"] == ["interactive"]
    body = r.json()
    assert body["text"] == "accendi la luce" and body["language"] == "it" and body["language_probability"] == 0.91
    _, _, _, params = Command.instances[-1].calls[-1]
    assert params["languages"] == "it,en" and params["prompts"] == '{"it": "luce"}' and "prompt" not in params


# ── XTTS (M4b) ───────────────────────────────────────────────────────────────

def test_xtts_license_and_worker_flags(tmp_path):
    import asyncio

    from sallama.speech import SpeechWorker

    store = model_store(tmp_path)

    async def pull(accepted):
        return [e async for e in speech.pull(store, "tts/xtts-v2", python="/py", env={}, accepted=accepted)]

    with pytest.raises(Exception, match="accept_licenses"):
        asyncio.run(pull([]))
    settings = Settings(home=tmp_path)
    spec = ModelSpec(name="tts/xtts-v2:latest", kind="tts", weights=tmp_path, ctx_size=0, device="CUDA1",
                     backend="xtts", source="tts_models/multilingual/multi-dataset/xtts_v2")
    argv = SpeechWorker(spec, settings, tmp_path).argv(1)
    assert argv[argv.index("--voices-dir") + 1] == str(tmp_path / "voices") and "--accept-license" not in argv
    settings.speech.accept_licenses = ["tts/xtts-v2"]
    assert "--accept-license" in SpeechWorker(spec, settings, tmp_path).argv(1)


def test_split_sentences():
    import importlib.util

    spec = importlib.util.spec_from_file_location("speech_worker", speech.WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    text = "Primo. " + "parola " * 60 + "fine. Corto!"
    pieces = worker.split_sentences(text, limit=200)
    assert all(len(p) <= 200 for p in pieces) and " ".join(pieces).split() == text.split()
    assert worker.split_sentences("Uno. Due.") == ["Uno. Due."]


def test_voices_routes(client, setup):
    pytest.importorskip("shutil").which("ffmpeg") or pytest.skip("no ffmpeg")
    settings = setup[0]
    sample = _wav() * 1  # 0.1 s: too short
    r = client.post("/v1/audio/voices", data={"name": "davide"}, files={"files": ("s.wav", sample, "audio/wav")})
    assert r.status_code == 400
    long = (b"RIFF" + struct.pack("<I", 36 + 96000) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
            + b"data" + struct.pack("<I", 96000) + b"\x00\x00" * 48000)
    r = client.post("/v1/audio/voices", data={"name": "davide"},
                    files=[("files", ("a.wav", long, "audio/wav")), ("files", ("b.wav", long, "audio/wav"))])
    assert r.status_code == 200 and r.json()["samples"] == 2
    assert sorted(p.name for p in (settings.home / "voices" / "davide").iterdir()) == ["sample-2.wav", "sample.wav"]
    assert [v["name"] for v in client.get("/v1/audio/voices").json()["voices"]] == ["davide"]
    assert client.post("/v1/audio/voices", data={"name": "../x"},
                       files={"files": ("a.wav", long, "audio/wav")}).status_code == 400
    assert client.delete("/v1/audio/voices/davide").json()["deleted"] is True
    assert client.delete("/v1/audio/voices/davide").status_code == 404


def test_out_of_memory_message_teaches_the_need():
    msg = "CUDA out of memory. Tried to allocate 20.62 GiB. GPU 0 has a total capacity of 15.57 GiB"
    assert audio.tried_bytes(msg) == int(20.62 * 2**30)
    assert audio.tried_bytes("Tried to allocate 512.00 MiB") == 512 * 2**20 and audio.tried_bytes("nope") == 0


def test_out_of_memory_reranks_the_rest(setup):
    """Learning "20 GiB" on GPU1 skips GPU0 (16 GB): straight to the CPU."""
    from sallama.engine import OutOfMemory

    settings, store, _ = setup

    class Big(FakeWorker):
        async def call(self, path, **kw):
            if (self.spec.device or "").lower() != "cpu":
                raise OutOfMemory(f"{self.spec.name}: CUDA out of memory. Tried to allocate 20.00 GiB.")
            return await super().call(path, **kw)

    manager = ModelManager(settings, store, engine_factory=Big)
    manager._gpu_reader = lambda: _gpus(free1=12, free0=12)
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/diarize", files={"file": ("m.wav", b"SECONDS=900", "audio/wav")})
        assert r.status_code == 200 and r.headers["X-Sallama-Device"] == "cpu"
        assert sorted(l.spec.device for l in manager.running()) == ["CUDA1", "cpu"]  # no copy on GPU0
        # The next long one goes to the CPU first.
        assert manager.speech_counters["oom_retry"] == 1
        c.post("/v1/audio/diarize", files={"file": ("m.wav", b"SECONDS=900", "audio/wav")})
        assert manager.speech_counters["oom_retry"] == 1


def test_command_models_are_never_the_default(setup):
    _, store, _ = setup
    _install(store, "stt/faster-whisper-small", "stt/faster-whisper-medium", "stt/whisper-medium")
    assert speech.resolve(store, "whisper-1", "stt").name.display == PARAKEET
    assert speech.resolve(store, "", "stt").name.display == PARAKEET
    assert speech.resolve(store, "medium", "stt").name.display == "stt/whisper-medium:latest"
    assert speech.resolve(store, "stt/faster-whisper-medium", "stt").name.display == "stt/faster-whisper-medium:latest"


def test_running_request_reserves_its_working_memory(setup):
    """M6: while a long request runs on a GPU, the memory it will grow to
    counts as taken; released when it ends."""
    settings, store, _ = setup
    seen = []

    class Watching(FakeWorker):
        async def call(self, path, **kw):
            seen.append({k: dict(l.work_reserved) for k, l in manager._loaded.items()})
            return await super().call(path, **kw)

    manager = ModelManager(settings, store, engine_factory=Watching)
    manager._gpu_reader = lambda: _gpus(free1=12, free0=12)
    name = speech.resolve(store, "diarize/nemotron-3", "diarize", {}).name.display
    manager.record_work(name, 900, 3 * 10**9)
    with TestClient(create_app(settings, store, manager)) as c:
        r = c.post("/v1/audio/diarize", files={"file": ("m.wav", b"SECONDS=900", "audio/wav")})
        assert r.status_code == 200 and r.headers["X-Sallama-Device"] != "cpu"
    [during] = seen
    [(key, reserved)] = during.items()
    assert key.startswith(name) and sum(reserved.values()) == manager.work_need(name, 900)
    assert all(not l.work_reserved for l in manager._loaded.values())  # released
