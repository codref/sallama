"""OpenAI audio endpoints, served by the speech workers (M4).

- POST /v1/audio/transcriptions  OpenAI's, multipart. Extras: granularity
  "char" (NeMo character timestamps) and ``duration`` in every JSON reply.
- POST /v1/audio/speech          OpenAI's, JSON. Extra: ``language``,
                                  ``secondary_language`` (Kokoro: ``en``
                                  says English words in it/fr/… as English;
                                  ``secondary_terms`` / ``native_terms``:
                                  extra words said in English / kept).
- POST /v1/audio/diarize         not OpenAI's: multipart ``file`` -> who spoke when.
- POST /v1/audio/voiceprints     not OpenAI's: float32 PCM crops -> speaker embeddings.
- GET/POST /v1/audio/voices, DELETE /v1/audio/voices/{name}: cloned voices
  for XTTS (``tts/xtts-v2``): multipart ``name`` and one or more ``files``
  (reference speech, 6-30 s each); stored as 24 kHz mono WAV.

``model`` may be a store name (``stt/parakeet-tdt-0.6b-v3``), the Hugging
Face id it loads (``nvidia/parakeet-tdt-0.6b-v3``) or an OpenAI name
(``whisper-1``, ``tts-1``): see ``speech.resolve``.

Where it runs (M4b): a ``device`` field (form, JSON or query) or the
``X-Sallama-Device`` header asks for ``auto`` (default), ``cpu``, ``gpu``,
``CUDA0`` or ``CUDA1``; a model's own ``device`` in the config wins. With
``auto`` the scheduler picks by the audio's length and free GPU memory, and
a request that runs out of GPU memory is retried on the next placement (the
CPU last, with ``speech.cpu_fallback``). The reply's ``X-Sallama-Device``
header says where it ran. Long transcriptions are cut at silences and run
on a worker per GPU at once (``speech.split``).
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import chunks, speech
from .chunks import AudioError
from .config import Settings
from .engine import OutOfMemory
from .manager import ModelManager, instance_key
from .scheduler import devices_of
from .store import Store

log = logging.getLogger(__name__)
VOICE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_TRIED = re.compile(r"Tried to allocate ([0-9.]+) ([KMGT]i?B)")
_UNITS = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


def tried_bytes(message: str) -> int:
    """PyTorch's "Tried to allocate 20.62 GiB" -> bytes (0 if absent)."""
    m = _TRIED.search(message or "")
    return int(float(m.group(1)) * _UNITS[m.group(2)[0]]) if m else 0

AUDIO_TYPES = {
    "mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac",
    "wav": "audio/wav", "pcm": "audio/pcm",
}
_FFMPEG_OUT = {
    "mp3": ["-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"],
    "aac": ["-c:a", "aac", "-b:a", "96k", "-f", "adts"],
    "flac": ["-c:a", "flac", "-f", "flac"],
    "pcm": ["-c:a", "pcm_s16le", "-ar", "24000", "-ac", "1", "-f", "s16le"],
}


async def convert(wav: bytes, fmt: str) -> bytes:
    """WAV from the worker -> the format the client asked for."""
    if fmt == "wav":
        return wav
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
        *_FFMPEG_OUT[fmt], "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(wav)
    if proc.returncode != 0:
        raise RuntimeError(f"converting to {fmt} failed: {err.decode(errors='replace')[-300:]}")
    return out


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def subtitles(segments: list[dict], vtt: bool) -> str:
    lines = ["WEBVTT", ""] if vtt else []
    for i, seg in enumerate(segments, 1):
        sep = "." if vtt else ","
        if not vtt:
            lines.append(str(i))
        lines.append(f"{_ts(seg['start'], sep)} --> {_ts(seg['end'], sep)}")
        lines.append(seg["text"].strip())
        lines.append("")
    return "\n".join(lines)


def openai_transcription(result: dict, fmt: str, granularities: set[str]) -> dict:
    """Worker result (parakeet's schema) -> OpenAI's verbose_json, plus extras."""
    segments = [
        {"id": i, "seek": 0, "start": float(s.get("start", 0)), "end": float(s.get("end", 0)),
         "text": str(s.get("segment", s.get("text", ""))), "tokens": [], "temperature": 0.0,
         "avg_logprob": 0.0, "compression_ratio": 0.0, "no_speech_prob": 0.0}
        for i, s in enumerate(result.get("segment_timestamps") or [])
    ]
    out = {"task": "transcribe", "language": result.get("language") or "",
           "duration": float(result.get("duration") or 0.0), "text": str(result.get("text") or "")}
    if fmt == "verbose_json":
        if "segment" in granularities or not granularities:
            out["segments"] = segments
        if "word" in granularities:
            out["words"] = [{"word": str(w.get("word", "")), "start": float(w.get("start", 0)),
                             "end": float(w.get("end", 0))} for w in result.get("word_timestamps") or []]
        if "char" in granularities:
            out["chars"] = result.get("char_timestamps") or []
    out["_segments"] = segments
    return out


def add_routes(app: FastAPI, settings: Settings, store: Store, manager: ModelManager) -> None:
    counters = manager.speech_counters

    def model_for(name: str, fam: str):
        return speech.resolve(store, name, fam, settings.speech.defaults)

    def requested_device(request: Request, model, value=None) -> str:
        """What the request may ask for: the model's own config device wins."""
        own = settings.models.get(model.name.display)
        if own is not None and own.device:
            return speech.normalize_device(own.device)
        if not settings.speech.client_device:
            return "auto"
        raw = value or request.query_params.get("device") or request.headers.get("X-Sallama-Device") or request.headers.get("X-Sallm-Device")
        try:
            return speech.normalize_device(str(raw) if raw else None)
        except ValueError as exc:
            raise AudioError(str(exc)) from None

    async def free_on(device: str | None) -> int:
        """Free bytes now on the GPU ``device`` names (0 if unknown)."""
        try:
            gpus = {g["index"]: g for g in await asyncio.to_thread(manager._gpu_reader)}
            i = devices_of(device, len(gpus) or 2)[0]
            return max(0, gpus[i]["total"] - gpus[i]["used"]) if i in gpus else 0
        except Exception:
            return 0

    async def watch_vram(pid: int | None, stop: asyncio.Event) -> int:
        """Peak GPU memory of the worker during a request, above its first
        reading (nvidia-smi every half second). The worker empties PyTorch's
        cache after each request, so the first reading is the weights; the
        cache holds what the request reserved until it ends, so the samples
        see the peak. Covers CTranslate2 (faster-whisper) as well."""
        if not pid:
            return 0
        base = peak = None
        while True:
            try:
                gpus = await asyncio.to_thread(manager._gpu_reader)
                used = sum(g.get("pids", {}).get(pid, 0) for g in gpus)
                base = used if base is None else base
                peak = used if peak is None else max(peak, used)
            except Exception:
                pass
            try:
                await asyncio.wait_for(stop.wait(), 0.5)
                return max(0, (peak or 0) - (base or 0))
            except asyncio.TimeoutError:
                continue

    async def run(model, call, *, keep_alive=None, seconds: float = 0.0, requested: str = "auto"):
        """Run ``call(engine)`` on the best placement for this request; on
        out-of-memory move on to the next. Returns (result, device it ran on)."""
        name = model.name.display
        options = await manager.speech_options(model, seconds, requested)
        tried: list[str | None] = []
        last: Exception | None = None
        while options:
            placement = options.pop(0)
            tried.append(placement)
            key = instance_key(name, placement)
            started = time.monotonic()
            where = placement or manager.speech_device_of(model) or "cuda"
            try:
                async with manager.use(name, keep_alive, placement=placement) as lease:
                    where = lease.loaded.spec.device or "cuda"
                    stop = asyncio.Event()
                    on_gpu = seconds > 0 and where.lower() != "cpu"
                    watcher = asyncio.create_task(watch_vram(lease.engine.pid if on_gpu else None, stop))
                    # M6: the memory this request will grow to is taken from now on,
                    # so a model loading meanwhile does not count on it.
                    expected = manager.work_need(name, seconds) if on_gpu else None
                    try:
                        with manager.reserve_work(lease.loaded, expected):
                            result = await call(lease.engine)
                    finally:
                        stop.set()
                        seen = await watcher
                    secs, work = getattr(lease.engine, "last_work", (0.0, None))
                    work = max(work or 0, seen) or None
            except OutOfMemory as exc:
                manager.stats.request(key, ok=False, error=str(exc)[:300], seconds=time.monotonic() - started)
                last = exc
                if not getattr(exc, "congestion_recorded", False):  # load failures are recorded at load
                    manager.congestion_event(key, "work_oom", device=where, detail=(
                        f"{seconds:.0f} s of audio: " if seconds else "") + str(exc)[:250])
                if seconds > 0 and where.lower() != "cpu":
                    # It needed more than this GPU had free (at least what
                    # PyTorch tried to allocate): learn that much, and not
                    # our own estimate, which would grow with every failure.
                    floor = max(await free_on(where), tried_bytes(str(exc)))
                    manager.record_work(name, seconds, floor, oom=True, device=where)
                    # Rank what is left again with what this taught (a GPU
                    # too small for it now comes after the CPU).
                    options = [o for o in await manager.speech_options(model, seconds, requested) if o not in tried]
                if options:
                    counters["oom_retry"] += 1
                    log.info("%s ran out of memory on %s (%.0f s of audio); trying %s", name, where, seconds,
                             options[0] or "its default device")
                continue
            except Exception as exc:
                manager.stats.request(key, ok=False, error=str(exc)[:300], seconds=time.monotonic() - started)
                raise
            if work is not None and secs > 0 and where.lower() != "cpu":
                manager.record_work(name, secs, work, device=where)
            if where.lower() == "cpu" and requested != "cpu":
                counters["cpu_fallback"] += 1
                if (manager.speech_device_of(model) or "").lower() != "cpu":  # not configured to: no GPU room
                    gpus_tried = ", ".join(p or "default" for p in tried[:-1]) or "none (ranked out)"
                    manager.congestion_event(key, "cpu_fallback", device="cpu",
                                             detail=f"{seconds:.0f} s of audio; GPUs tried: {gpus_tried}")
            manager.stats.request(key, seconds=time.monotonic() - started)
            return result, where
        raise last or OutOfMemory(f"{name}: no device to run on")

    def tagged(resp: Response, where: str) -> Response:
        resp.headers["X-Sallama-Device"] = where
        return resp

    async def upload(request: Request):
        form = await request.form()
        file = form.get("file")
        if file is None or not hasattr(file, "read"):
            raise AudioError("file is required (multipart/form-data)")
        data = await file.read()
        if not data:
            raise AudioError("file is empty")
        return form, data

    async def transcribe_split(model, pcm: bytes, seconds: float, params: dict, keep_alive):
        """Long audio in pieces, on a worker per GPU with room at once; None
        when it is short enough for one request. Cutting is what keeps a long
        recording off the out-of-memory path (parakeet's attention grows
        faster than the audio: 25 minutes in one pass wants 20 GiB), so a
        recording is cut even when only one worker can take the pieces."""
        sp = settings.speech.split
        if seconds < sp.min_seconds:
            return None
        replicas = (await manager.speech_options(model, sp.chunk_seconds, "gpu", only_fitting=True))[:sp.max_replicas]
        devices = [p or manager.speech_device_of(model) or "gpu" for p in replicas]
        if sp.use_cpu and "cpu" not in [d.lower() for d in devices]:
            devices.append("cpu")
        # No GPU has room for even a piece now: one at a time, each placed
        # (and falling back to the CPU) as a request of its own.
        devices = list(dict.fromkeys(devices)) or ["auto"]
        cuts = chunks.cut_points(seconds, sp.chunk_seconds, await chunks.silences(pcm))
        pieces = chunks.slices(pcm, cuts)
        log.info("%s: %.0f s of audio in %d pieces on %s", model.name.display, seconds, len(pieces),
                 ", ".join(devices))
        counters["split_requests"] += 1
        counters["chunks"] += len(pieces)
        todo: asyncio.Queue[int] = asyncio.Queue()
        for i in range(len(pieces)):
            todo.put_nowait(i)
        results: dict[int, dict] = {}
        used: set[str] = set()

        async def piece(i: int, requested: str, ka):
            start, part = pieces[i]
            data = chunks.to_wav(part)

            async def call(engine):
                return (await engine.call("/transcribe", content=data, params={**params, "suffix": ".wav"})).json()

            result, where = await run(model, call, keep_alive=ka, seconds=chunks.seconds_of(part),
                                      requested=requested)
            results[i] = result
            used.add(where)

        async def worker(device: str):
            default = manager.speech_device_of(model)
            ka = keep_alive if device == "auto" or (default or "").lower() == device.lower() else 60
            while True:
                try:
                    i = todo.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await piece(i, device, ka)
                except OutOfMemory as exc:
                    log.info("%s: worker on %s out of memory (%s); others take its pieces",
                             model.name.display, device, exc)
                    todo.put_nowait(i)
                    return

        await asyncio.gather(*(worker(d) for d in devices))
        for i in range(len(pieces)):  # what every worker gave up on
            if i not in results:
                await piece(i, "auto", keep_alive)
        merged = chunks.merge([(pieces[i][0], results[i]) for i in range(len(pieces))])
        return merged, ",".join(sorted(used))

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        form, data = await upload(request)
        fmt = str(form.get("response_format") or "json")
        if fmt not in ("json", "text", "verbose_json", "srt", "vtt"):
            raise AudioError(f"unsupported response_format {fmt!r}")
        granularities = {str(g) for key in ("timestamp_granularities[]", "timestamp_granularities")
                         for g in form.getlist(key)}
        granularities = {p.strip() for g in granularities for p in g.split(",") if p.strip()}
        model = model_for(str(form.get("model") or ""), "stt")
        requested = requested_device(request, model, form.get("device"))
        pcm = await chunks.decode(data)
        seconds = chunks.seconds_of(pcm)
        params = {"suffix": ".wav", "timestamps": "1"}
        for key in ("language", "prompt", "languages", "prompts"):
            if form.get(key):
                params[key] = str(form.get(key))
        keep_alive = form.get("keep_alive")

        done = await transcribe_split(model, pcm, seconds, params, keep_alive) if requested == "auto" else None
        if done is None:
            wav = chunks.to_wav(pcm)

            async def call(engine):
                return (await engine.call("/transcribe", content=wav, params=params)).json()

            done = await run(model, call, keep_alive=keep_alive, seconds=seconds, requested=requested)
        result, where = done
        out = openai_transcription(result, fmt, granularities)
        segments = out.pop("_segments")
        if fmt == "text":
            return tagged(PlainTextResponse(out["text"]), where)
        if fmt in ("srt", "vtt"):
            return tagged(PlainTextResponse(subtitles(segments, fmt == "vtt")), where)
        if fmt == "json":
            return tagged(JSONResponse({"text": out["text"], "duration": out["duration"],
                                        "usage": {"type": "duration", "seconds": int(round(out["duration"]))}}),
                          where)
        if result.get("language_prob") is not None:
            out["language_probability"] = result["language_prob"]
        return tagged(JSONResponse({**out, "model": model.name.display}), where)

    @app.post("/v1/audio/speech")
    async def speech_(request: Request):
        try:
            body = await request.json()
        except ValueError:
            raise AudioError("invalid JSON body") from None
        text = str(body.get("input") or "")
        if not text.strip():
            raise AudioError("input is required")
        fmt = str(body.get("response_format") or "mp3")
        if fmt not in AUDIO_TYPES:
            raise AudioError(f"unsupported response_format {fmt!r}")
        speed = float(body.get("speed") or 1.0)
        if not 0.25 <= speed <= 4.0:
            raise AudioError("speed must be between 0.25 and 4.0")
        model = model_for(str(body.get("model") or ""), "tts")
        requested = requested_device(request, model, body.get("device"))
        req = {"input": text, "voice": body.get("voice"), "speed": speed, "language": body.get("language")}
        if body.get("secondary_language"):
            # Kokoro: English words in non-English text said as English.
            req["secondary_language"] = str(body["secondary_language"])
            for key in ("secondary_terms", "native_terms"):  # extra words, each way
                words = body.get(key)
                if isinstance(words, list) and words:
                    req[key] = [str(w) for w in words][:2000]

        async def call(engine):
            return (await engine.call("/speech", json_body=req)).content

        wav, where = await run(model, call, keep_alive=body.get("keep_alive"), requested=requested)
        return tagged(Response(await convert(wav, fmt), media_type=AUDIO_TYPES[fmt]), where)

    @app.post("/v1/audio/diarize")
    async def diarize(request: Request):
        form, data = await upload(request)
        model = model_for(str(form.get("model") or ""), "diarize")
        requested = requested_device(request, model, form.get("device"))
        pcm = await chunks.decode(data)
        wav = chunks.to_wav(pcm)

        async def call(engine):
            return (await engine.call("/diarize", content=wav, params={"suffix": ".wav"})).json()

        result, where = await run(model, call, keep_alive=form.get("keep_alive"), seconds=chunks.seconds_of(pcm),
                                  requested=requested)
        return tagged(JSONResponse({"model": model.name.display, "source_model": result.get("model", ""),
                                    "turns": result.get("turns") or []}), where)

    @app.post("/v1/audio/voiceprints")
    async def voiceprints(request: Request):
        q = request.query_params
        data = await request.body()
        if not data or len(data) % 4:
            raise AudioError("body must be float32 little-endian PCM")
        lengths = q.get("lengths") or str(len(data) // 4)
        model = model_for(q.get("model") or "", "voiceprint")
        requested = requested_device(request, model)
        rate = q.get("sample_rate") or "16000"
        params = {"sample_rate": rate, "lengths": lengths}

        async def call(engine):
            return (await engine.call("/voiceprint", content=data, params=params)).json()

        try:
            seconds = len(data) / 4 / float(rate)
        except ValueError:
            raise AudioError("sample_rate must be a number") from None
        result, where = await run(model, call, keep_alive=q.get("keep_alive"), seconds=seconds, requested=requested)
        return tagged(JSONResponse({"model": model.name.display, "source_model": result.get("model", ""),
                                    "dim": result.get("dim"), "embeddings": result.get("embeddings") or []}), where)

    # ── cloned voices (XTTS) ─────────────────────────────────────────────
    root = speech.voices_dir(settings)

    def voice_dir(name: str) -> Path:
        if not VOICE_NAME.fullmatch(name or ""):
            raise AudioError("voice name: letters, digits, '_', '-', '.' (up to 64), not starting with a symbol")
        return root / name

    def describe(folder: Path) -> dict:
        files = sorted(folder.glob("*.wav"))
        return {"name": folder.name, "samples": len(files), "bytes": sum(f.stat().st_size for f in files),
                "updated_at": max((f.stat().st_mtime for f in files), default=0.0)}

    @app.get("/v1/audio/voices")
    async def list_voices():
        folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        return {"voices": [describe(p) for p in folders],
                "builtin": "XTTS speakers by name with '@' (\"@Ana Florence\")"}

    @app.post("/v1/audio/voices")
    async def add_voice(request: Request):
        form = await request.form()
        folder = voice_dir(str(form.get("name") or ""))
        uploads = [f for key in ("files", "files[]", "file") for f in form.getlist(key) if hasattr(f, "read")]
        if not uploads:
            raise AudioError("at least one audio file is required (multipart field 'files')")
        root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=root))
        try:
            for n, upload_file in enumerate(uploads):
                data = await upload_file.read()
                out, err, code = await chunks._ffmpeg(
                    ["-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                     "-f", "wav", "pipe:1"], data)
                if code != 0 or len(out) < 44 + 24000 * 2:
                    raise AudioError(f"sample {n + 1}: not audio, or under a second "
                                     f"({err.decode(errors='replace').strip()[-200:]})")
                (tmp / ("sample.wav" if n == 0 else f"sample-{n + 1}.wav")).write_bytes(out)
            old = root / f".old-{folder.name}-{time.time_ns()}"
            if folder.exists():
                folder.rename(old)
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        log.info("voice %s stored (%d samples)", folder.name, len(uploads))
        return describe(folder)

    @app.delete("/v1/audio/voices/{name}")
    async def delete_voice(name: str):
        folder = voice_dir(name)
        if not folder.is_dir():
            return JSONResponse({"error": {"message": f"no voice {name!r}"}}, status_code=404)
        shutil.rmtree(folder)
        return {"name": name, "deleted": True}
