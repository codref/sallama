"""The part of a model that reads images: room for it, a load it did not fit
in, and an engine that crashes (2026-12-25: medgemma2:26b lacked 4 MB, said it
was ready and died on the first image)."""

from __future__ import annotations

import asyncio
import json
import stat
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sallama import gpu
from sallama.api import create_app
from sallama.config import Settings
from sallama.engine import ImageOutOfMemory, ModelSpec, build_argv, image_part_failed
from sallama.manager import IMAGE_BUFFER, ModelManager
from sallama.store import MT_PROJECTOR

from helpers import GB, FakeGpuHost, add_model, model_store

MIB = 2**20
READY = "0.01.797.366 I srv  server_run_i: model loaded\n"
MEDGEMMA = """0.01.423.579 I cmn          init: llama threadpool init, n_threads = 16
0.01.763.401 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 150.63 MiB on device 0: cudaMalloc failed: out of memory
0.01.763.405 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 157943808
0.01.763.428 I srv    load_model: loaded multimodal model, '/x/mmproj'
""" + READY
WITH_SOUND = """0.01.423.579 I cmn          init: llama threadpool init, n_threads = 16
0.01.763.405 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 106186752
0.01.763.406 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 150626304
0.01.763.407 W init_audio: audio input is in experimental stage and may have reduced quality:
0.01.763.408 W     https://example.invalid/pull/1
0.01.763.428 I srv    load_model: loaded multimodal model, '/x/mmproj'
""" + READY
RETRIED = """0.01.100.000 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer of size 99
0.01.100.001 W graph_reserve: compute buffer allocation failed, retrying without pipeline parallelism
0.01.423.579 I cmn          init: llama threadpool init, n_threads = 16
0.01.763.428 I srv    load_model: loaded multimodal model, '/x/mmproj'
""" + READY


# ── reading the signs ────────────────────────────────────────────────────────

def test_a_failed_image_part_shows_in_the_log():
    assert "157943808" in image_part_failed(MEDGEMMA)
    assert image_part_failed(WITH_SOUND).count("failed to allocate") == 2
    assert image_part_failed(RETRIED) == ""  # the main model's, and it recovered
    assert image_part_failed(READY) == "" and image_part_failed("") == ""


def test_memory_the_driver_keeps_is_not_free(monkeypatch):
    def run(argv, **_):
        out = ("0, GPU-a, NVIDIA GeForce RTX 5060 Ti, 8965, 6977, 16311, 3, 40\n"
               "1, GPU-b, NVIDIA Other, 100, [N/A], 16000, 3, 40\n") if "--query-gpu" in argv[1] else "GPU-a, 7, 900\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out)

    monkeypatch.setattr(gpu.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    a, b = gpu.gpu_status()
    assert (a["used"], a["total"], a["pids"]) == (8965 * MIB, (8965 + 6977) * MIB, {7: 900 * MIB})
    assert b["total"] == 16000 * MIB  # it does not say what is free
    assert a["link"] is None  # nor how it is connected


def test_link_speed(monkeypatch):
    def run(argv, **_):
        out = ("0, GPU-a, NVIDIA Fast, 1, 2, 3, 0, 40, 5, 16\n1, GPU-b, NVIDIA Slow, 1, 2, 3, 0, 40, 4, 4\n"
               "2, GPU-c, NVIDIA Mute, 1, 2, 3, 0, 40, [N/A], [N/A]\n") if "--query-gpu" in argv[1] else ""
        return subprocess.CompletedProcess(argv, 0, stdout=out)

    monkeypatch.setattr(gpu.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    fast, slow, mute = (g["link"] for g in gpu.gpu_status())
    assert fast == 8 * slow and 7e9 < slow < 8e9 and mute is None


# ── placing ──────────────────────────────────────────────────────────────────

NAME = "eyes:9b"


def add_projector(store, name, size=3 * MIB):
    model = store.get(name)
    path = store.manifest_path(model.name)
    data = json.loads(path.read_text())
    digest = "sha256:" + "e" * 64
    blob = store.blob_path(digest)
    blob.write_bytes(b"\0" * size)
    data["layers"].append({"mediaType": MT_PROJECTOR, "digest": digest, "size": size})
    path.write_text(json.dumps(data))


@pytest.fixture
def box(tmp_path):
    settings = Settings(home=tmp_path)
    sch = settings.scheduler
    sch.min_residency, sch.parking, sch.affinity, sch.load_wait = 0, False, False, 0.6
    store = model_store(tmp_path)
    add_model(store, NAME, embedding=False)
    add_projector(store, NAME)
    host = FakeGpuHost({NAME: 5 * GB})
    return settings, store, host, ModelManager(settings, store, engine_factory=host.engine, gpu_reader=host.read)


def test_room_is_kept_for_the_image_part(box):
    _, store, host, manager = box
    model = store.get(NAME)
    spec = manager.spec(model)
    assert spec.projector
    need = lambda s: sum(manager.estimate(model, s, host.read()).values())
    blind = need(replace(spec, projector=None))
    assert need(spec) - blind == 3 * MIB + IMAGE_BUFFER
    assert need(replace(spec, image_cpu=True)) == blind


def test_the_image_part_on_the_cpu():
    spec = ModelSpec("m", "completion", "/w", 4096, projector="/p")
    on_cpu = replace(spec, image_cpu=True)
    assert "--no-mmproj-offload" not in build_argv(spec, "llama-server", 1)
    assert "--no-mmproj-offload" in build_argv(on_cpu, "llama-server", 1)
    assert spec.memory_id() != on_cpu.memory_id()  # it takes less of the GPU
    assert spec.fingerprint() == on_cpu.fingerprint()  # parked caches fit both


def test_last_resort_is_the_cpu_for_images_only(box):
    """Nothing to unload, no experts to move: the model still loads."""
    _, store, host, manager = box

    async def no_room_for_images(spec):
        if not spec.image_cpu:
            raise ImageOutOfMemory("the image part of eyes:9b does not fit in free GPU memory")

    host.before_alloc = no_room_for_images

    async def go():
        async with manager.use(NAME) as lease:
            assert lease.spec.image_cpu and lease.spec.projector
        assert len(host.engines) == 2
        assert [e.detail for e in manager.congestion.recent if e.reason == "oom_retry"] == ["image part on the CPU"]
        assert not manager.pending_restart(manager._loaded[NAME])
        await manager.shutdown()

    asyncio.run(go())


# ── a real process ───────────────────────────────────────────────────────────

SERVER = '''#!{python}
import json, os, pathlib, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
here = pathlib.Path(__file__).parent
args = sys.argv[1:]
with open(here / "starts", "a") as f:
    f.write(json.dumps(args) + "\\n")
print((here / ("log_cpu" if "--no-mmproj-offload" in args else "log")).read_text(), flush=True)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, data, kind="application/json"):
        self.send_response(200); self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send(b"[]" if self.path.startswith("/slots") else b"{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        crashes = here / "crashes"
        left = int(crashes.read_text())
        if left:
            crashes.write_text(str(left - 1))
            self.server.socket.close(); self.connection.close()
            time.sleep(0.3)  # as while its core is written
            os._exit(139)
        usage = {{"prompt_tokens": 3, "completion_tokens": 1}}
        if body.get("stream"):
            events = [{{"choices": [{{"delta": {{"content": "ok"}}}}]}},
                      {{"choices": [{{"delta": {{}}, "finish_reason": "stop"}}]}}, {{"choices": [], "usage": usage}}]
            self.send(("".join(f"data: {{json.dumps(e)}}\\n\\n" for e in events) + "data: [DONE]\\n\\n").encode(),
                      "text/event-stream")
        else:
            self.send(json.dumps({{"choices": [{{"message": {{"role": "assistant", "content": "ok"}}}}],
                                   "usage": usage}}).encode())

ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()
'''


@pytest.fixture
def real(tmp_path):
    """The API over real processes of a small stand-in for llama-server."""
    folder = tmp_path / "engine"
    folder.mkdir()
    server = folder / "llama-server"
    server.write_text(SERVER.format(python=sys.executable))
    server.chmod(server.stat().st_mode | stat.S_IXUSR)
    for name, text in (("log", READY), ("log_cpu", READY), ("crashes", "0"), ("starts", "")):
        (folder / name).write_text(text)
    settings = Settings(home=tmp_path)
    settings.engine.llama_server = str(server)
    settings.scheduler.parking = settings.scheduler.affinity = False
    settings.scheduler.load_wait = 0.6
    store = model_store(tmp_path)
    add_model(store, NAME, embedding=False)
    add_projector(store, NAME)
    manager = ModelManager(settings, store)
    with TestClient(create_app(settings, store, manager), raise_server_exceptions=False) as client:
        yield SimpleNamespace(client=client, folder=folder, manager=manager,
                              starts=lambda: [json.loads(l) for l in (folder / "starts").read_text().splitlines()])


def ollama(real):
    return real.client.post("/api/chat", json={"model": NAME, "stream": False,
                                               "messages": [{"role": "user", "content": "hi"}]})


def openai(real, stream=False):
    return real.client.post("/v1/chat/completions", json={"model": NAME, "stream": stream,
                                                          "messages": [{"role": "user", "content": "hi"}]})


@pytest.mark.parametrize("ask", [ollama, openai, lambda r: openai(r, stream=True)])
def test_a_crash_is_retried_once_on_a_new_engine(real, ask):
    assert ask(real).status_code == 200 and len(real.starts()) == 1
    (real.folder / "crashes").write_text("1")
    reply = ask(real)
    assert reply.status_code == 200 and "ok" in reply.text
    assert len(real.starts()) == 2


@pytest.mark.parametrize("ask", [ollama, openai])
def test_a_second_crash_is_an_error_that_says_so(real, ask):
    (real.folder / "crashes").write_text("2")
    reply = ask(real)
    assert reply.status_code == 500 and "crashed (code 139)" in reply.text
    assert len(real.starts()) == 2  # not over and over
    assert ask(real).status_code == 200  # and the next request finds a new engine


def test_unloading_during_a_request_is_no_crash(real):
    """stop() ends the connection as well: the model must not come back."""
    async def go():
        engine = real.manager._engine_factory(real.manager.spec(real.manager.store.get(NAME)))
        await engine.start()
        engine._stopping = True
        import httpx

        assert "unloaded" in str(await engine._lost(httpx.ReadError("x")))
        engine._stopping = False
        assert "in time" in str(await engine._lost(httpx.ReadTimeout("x")))
        await engine.stop()

    asyncio.run(go())


def test_a_load_without_its_image_part_is_not_ready(real):
    """The engine says it is ready: its log says otherwise."""
    (real.folder / "log").write_text(MEDGEMMA)
    started = time.monotonic()
    assert ollama(real).status_code == 200
    first, second = real.starts()
    assert "--no-mmproj-offload" not in first and "--no-mmproj-offload" in second
    assert time.monotonic() - started < 10
