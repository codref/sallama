"""One speech model in its own process (PLAN.md §3, M4).

Run by sallama with the Python of the environment that has the speech
libraries (parakeet's: torch, NeMo, faster-whisper, kokoro), not ours:

    <python> speech_worker.py --family stt --backend nemo \
        --model nvidia/parakeet-tdt-0.6b-v3 --port 40123 --device cuda

It loads the model, then answers on 127.0.0.1 (stdlib HTTP server, so it
needs nothing from sallama's environment). The loading and inference
code is parakeet's own (``pawn_core``, ``pawn_diarize``), so results match
what parakeet produced in-process. sallama shows the worker one GPU
(CUDA_VISIBLE_DEVICES), so "cuda" is that GPU. Killing the process is how
its memory is given back.

Families and endpoints:

- stt (nemo | whisper): POST /transcribe, audio bytes in any format ffmpeg
  reads; query language, timestamps. JSON: text, duration, language,
  word_timestamps, segment_timestamps, char_timestamps (parakeet's schema).
- stt (fwcommand): the same endpoint for short voice commands (pawn's edge
  ASR, ``pawn_core.command_asr``); query language, prompt, languages (comma
  list to pick from), prompts (JSON per language). JSON: text, language,
  language_prob, duration.
- tts (kokoro): POST /speech, JSON {input, voice, speed, language}. WAV.
- tts (xtts): the same; ``voice`` is a cloned voice (a folder of WAV
  samples under ``--voices-dir``, kept by sallama's /v1/audio/voices)
  or ``@Name`` for a built-in speaker. An unknown voice is a 404. Loads only
  with ``--accept-license`` (Coqui Public Model License, non-commercial).
- diarize (nemotron | pyannote): POST /diarize, audio bytes. JSON: turns
  [{speaker, start, end}].
- voiceprint (titanet | pyannote): POST /voiceprint, float32 mono PCM of one
  or more crops back to back; query sample_rate and lengths (samples per
  crop, comma separated). JSON: embeddings (L2-normalised), dim.

``--download`` fetches the model into the Hugging Face cache and exits.

Every reply carries ``X-Audio-Seconds`` (the input's length, when it is
audio) and, on a GPU, ``X-Work-Bytes``: the peak memory the request took
beyond what was allocated before it. sallama learns from these how much
GPU memory a request of a given length needs (M4b). After each request the
allocator's cache is emptied, so free memory goes back to the weights.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

log = logging.getLogger("speech_worker")

SAMPLE_RATE = 16000  # what the speech models take; audio is converted to it

# Hugging Face repos behind short model names (for --download).
WHISPER_REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "tiny": "Systran/faster-whisper-tiny",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def _jsonable(value):
    """NeMo timestamps hold numpy and torch scalars."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def to_wav(data: bytes, suffix: str = "") -> str:
    """Any audio ffmpeg reads -> a 16 kHz mono 16-bit WAV file (caller deletes it)."""
    src = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".audio")
    src.write(data)
    src.close()
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    out.close()
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", src.name,
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", out.name],
            capture_output=True, timeout=600,
        )
        if proc.returncode != 0:
            os.unlink(out.name)
            raise ValueError("cannot decode audio: " + proc.stderr.decode(errors="replace").strip()[-300:])
        return out.name
    finally:
        os.unlink(src.name)


def _duration(path: str) -> float:
    import soundfile as sf

    info = sf.info(path)
    return info.frames / float(info.samplerate or 1)


# ── families ─────────────────────────────────────────────────────────────────

def _no_cuda_graphs(model) -> None:
    """NeMo's greedy TDT/RNNT decoder captures CUDA graphs; emptying
    PyTorch's cache after a request (which hands its memory back, so the
    scheduler can place by real free memory) then makes the next request
    fail with "illegal memory access". Decoding without graphs is as exact
    and, next to the encoder, barely slower."""
    try:
        from omegaconf import open_dict

        dec = model.cfg.decoding
        with open_dict(dec):
            dec.greedy.use_cuda_graph_decoder = False
        model.change_decoding_strategy(dec, verbose=False)
    except Exception as exc:  # noqa: BLE001 - an older NeMo without the option
        log.warning("cannot turn off CUDA graph decoding: %s", exc)


class CommandSTT:
    """faster-whisper for voice commands, decoded as pawn-server's edge ASR does."""

    def __init__(self, model: str, device: str):
        from faster_whisper import WhisperModel

        # int8 as pawn's edge ASR runs it (edge.asr_compute_type).
        self.model = WhisperModel(model, device="cpu" if device == "cpu" else "cuda",
                                  compute_type="int8")

    def transcribe(self, path: str, query: dict) -> dict:
        from faster_whisper import decode_audio
        from pawn_core.command_asr import transcribe_command

        languages = tuple(dict.fromkeys(c.strip().lower().replace("-", "_").split("_")[0]
                                        for c in (query.get("languages") or "").split(",") if c.strip()))
        prompts = json.loads(query["prompts"]) if query.get("prompts") else {}
        if not isinstance(prompts, dict):
            raise ValueError("prompts must be a JSON object")
        audio = decode_audio(path, sampling_rate=SAMPLE_RATE)
        out = transcribe_command(
            self.model, audio, language=(query.get("language") or "").strip().lower(),
            prompt=query.get("prompt") or "", languages=languages,
            prompts={str(k).strip().lower(): str(v or "") for k, v in prompts.items()})
        return {**out, "language": out.get("language") or "", "duration": _duration(path)}


class STT:
    def __init__(self, backend: str, model: str, device: str):
        if backend == "fwcommand":
            self.command = CommandSTT(model, device)
            self.backend = backend
            return
        from pawn_core.transcription import TranscriptionEngine

        kwargs = {"model_name": model} if backend == "nemo" else {"whisper_model_name": model}
        self.engine = TranscriptionEngine(device=device, backend=backend, verbose=False, **kwargs)
        if backend == "nemo":
            self.engine._initialize_model()
            _no_cuda_graphs(self.engine.model)
        else:
            self.engine._initialize_whisper_model()
        self.backend = backend

    def transcribe(self, path: str, language: str | None, timestamps: bool) -> dict:
        if self.backend == "whisper":
            self.engine.language = language or None
        result = self.engine.transcribe([path], include_timestamps=timestamps)[0]
        result = _jsonable(result)
        result["duration"] = _duration(path)
        result["language"] = language or ""
        return result


class TTS:
    def __init__(self, backend: str, model: str, device: str):
        from pawn_core.tts import TTSEngine

        # An explicit index: the engine's own GPU picking would look at every
        # GPU's free memory, and this process sees only its own.
        self.engine = TTSEngine(device="cuda:0" if device == "cuda" else device)
        self.engine.synthesize("Ready.")  # loads the English pipeline now, not on the first request

    def speech(self, text: str, voice: str | None, speed: float, language: str | None,
               secondary_language: str | None = None, secondary_terms: list | None = None,
               native_terms: list | None = None) -> bytes:
        voice = voice or self.engine.voice
        if not language:
            # Native Kokoro voices start with their language letter (if_sara: Italian).
            native = self.engine._resolve_voice(voice)
            language = native[0] if len(native) > 2 and native[2] == "_" else None
        # Only when asked: an older pawn_core has no secondary_language.
        extra: dict = {}
        if secondary_language:
            extra["secondary_language"] = secondary_language
            if secondary_terms:
                extra["secondary_terms"] = secondary_terms
            if native_terms:
                extra["native_terms"] = native_terms
        return self.engine.synthesize(text, speed=speed, language_id=language, voice=voice, **extra)


class UnknownVoice(LookupError):
    pass


XTTS_CHUNK_CHARS = 200  # XTTS' per-language limit is ~200-270 characters


def split_sentences(text: str, limit: int = XTTS_CHUNK_CHARS) -> list[str]:
    """Pieces of at most ``limit`` characters, cut at sentence ends (else at
    spaces). parakeet already sends short chunks; this is for other clients."""
    import re

    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?;:…])\s+", " ".join(text.split())):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 3 else limit
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if pieces and len(pieces[-1]) + 1 + len(sentence) <= limit:
            pieces[-1] = f"{pieces[-1]} {sentence}"
        elif sentence:
            pieces.append(sentence)
    return [p for p in pieces if p]


class XTTS:
    """XTTS-v2 (coqui-tts), resident; conditioning latents cached per voice."""

    def __init__(self, model: str, device: str, voices_dir: str, accept_license: bool):
        if not accept_license:
            raise RuntimeError("XTTS-v2 is under the Coqui Public Model License (non-commercial); add "
                               "tts/xtts-v2 to speech.accept_licenses in sallama's config to use it")
        os.environ["COQUI_TOS_AGREED"] = "1"
        from pawn_core.tts_worker import XTTS_LANG_IDS, _soundfile_loader
        from TTS.api import TTS as CoquiTTS

        _soundfile_loader()
        self.lang_ids = XTTS_LANG_IDS
        api = CoquiTTS(model or "tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False)
        api.to("cpu" if device == "cpu" else "cuda")
        self.model = api.synthesizer.tts_model
        self.speakers = self.model.speaker_manager.speakers if self.model.speaker_manager else {}
        self.rate = int(getattr(self.model.config.audio, "output_sample_rate", 24000) or 24000)
        self.voices_dir = voices_dir
        self.latents: dict[str, tuple] = {}  # voice -> (files and mtimes, gpt latent, speaker embedding)
        warm = "Ana Florence" if "Ana Florence" in self.speakers else next(iter(sorted(self.speakers)), "")
        if warm:
            self.speak("Ready.", "@" + warm, 1.0, "en")  # compiles kernels now, not on the first request

    def _voice(self, voice: str | None):
        name = (voice or "@Ana Florence").strip()
        name = name[5:] if name.lower().startswith("xtts:") else name
        if name.startswith("@") or (name in self.speakers and not os.path.isdir(os.path.join(self.voices_dir, name))):
            speaker = name.lstrip("@")
            if speaker not in self.speakers:
                raise UnknownVoice(f"unknown XTTS speaker {speaker!r}")
            return tuple(self.speakers[speaker].values())
        folder = os.path.join(self.voices_dir, name)
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.lower().endswith((".wav", ".flac"))) if os.path.isdir(folder) else []
        if not files or "/" in name or name.startswith("."):
            raise UnknownVoice(f"unknown voice {name!r}: upload its samples to /v1/audio/voices first")
        stamp = tuple((f, os.path.getmtime(f)) for f in files)
        cached = self.latents.get(name)
        if cached is None or cached[0] != stamp:
            gpt, emb = self.model.get_conditioning_latents(audio_path=files)
            cached = self.latents[name] = (stamp, gpt, emb)
        return cached[1], cached[2]

    def speak(self, text: str, voice: str | None, speed: float, language: str | None,
              secondary_language: str | None = None, secondary_terms: list | None = None,
              native_terms: list | None = None) -> bytes:  # noqa: ARG002 (Kokoro only)
        import io

        import numpy as np
        import soundfile as sf

        gpt, emb = self._voice(voice)
        lang = (language or "en").strip().lower().replace("_", "-").split("-")[0]
        lang = self.lang_ids.get(lang, lang)
        parts = []
        for piece in split_sentences(text):
            wav = self.model.inference(piece, lang, gpt, emb, speed=speed)["wav"]
            parts.append(wav.cpu().numpy() if hasattr(wav, "cpu") else np.asarray(wav))
        buf = io.BytesIO()
        sf.write(buf, np.concatenate(parts) if parts else np.zeros(1, dtype="float32"), self.rate,
                 format="WAV", subtype="PCM_16")
        return buf.getvalue()


class Diarize:
    def __init__(self, backend: str, model: str, device: str):
        from pawn_diarize.core.diar_backends import build_diarization_backend, resolve_nemotron_runtime_model_id

        if backend == "nemotron":
            model = resolve_nemotron_runtime_model_id(model)
        self.backend = build_diarization_backend(backend, model_id=model, device=device,
                                                 hf_token=os.environ.get("HF_TOKEN"))
        self.model = getattr(self.backend, "model_id", model)

    def diarize(self, path: str) -> dict:
        import soundfile as sf
        import torch

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = {"waveform": torch.from_numpy(data.T.copy()), "sample_rate": sr,
                 "uri": os.path.basename(path)}
        return {"turns": _jsonable(self.backend.diarize_file(audio)), "model": self.model}


class Voiceprint:
    def __init__(self, backend: str, model: str, device: str):
        from pawn_diarize.core.voice_embeddings import build_embedding_extractor

        self.extractor = build_embedding_extractor(model, device=device, hf_token=os.environ.get("HF_TOKEN"))
        self.model = getattr(self.extractor, "model_id", model)

    def embed(self, pcm: bytes, sample_rate: int, lengths: list[int]) -> dict:
        import numpy as np
        import torch

        samples = np.frombuffer(pcm, dtype="<f4")
        if sum(lengths) != len(samples):
            raise ValueError(f"lengths add up to {sum(lengths)} samples, body has {len(samples)}")
        out, at = [], 0
        for n in lengths:
            crop = torch.from_numpy(samples[at:at + n].copy()).unsqueeze(0)
            at += n
            out.append([float(x) for x in self.extractor.extract(crop, sample_rate)])
        return {"embeddings": out, "dim": len(out[0]) if out else int(getattr(self.extractor, "dim", 0)),
                "model": self.model}


class Speech:
    """The tts family: Kokoro or XTTS by backend."""

    def __new__(cls, backend: str, model: str, device: str):
        if backend == "xtts":
            xtts = XTTS(model, device, OPTIONS.get("voices_dir", ""), bool(OPTIONS.get("accept_license")))
            xtts.speech = xtts.speak
            return xtts
        return TTS(backend, model, device)


FAMILIES = {"stt": STT, "tts": Speech, "diarize": Diarize, "voiceprint": Voiceprint}
OPTIONS: dict = {}  # --voices-dir, --accept-license


# ── GPU memory per request ───────────────────────────────────────────────────

def _gpu_begin() -> int | None:
    """Allocated bytes now, with the peak counter reset; None off the GPU."""
    if Handler.info.get("device") == "cpu":
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.reset_peak_memory_stats()
        return int(torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001 - measuring must never break a request
        return None


def _gpu_end(before: int | None) -> int | None:
    """Peak bytes above ``before``; then give cached blocks back to the driver."""
    if before is None:
        return None
    try:
        import torch

        peak = int(torch.cuda.max_memory_allocated())
        torch.cuda.empty_cache()
        return max(0, peak - before)
    except Exception:  # noqa: BLE001
        return None


def _release() -> None:
    """After a failed request: free what its tensors held."""
    if Handler.info.get("device") == "cpu":
        return
    try:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ── HTTP ─────────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    server_version = "sallama-speech-worker"
    worker = None  # the loaded family object
    info: dict = {}
    lock = threading.Lock()  # one inference at a time (sallama sends one anyway)

    def log_message(self, fmt, *args):  # quieter than the default (stderr per request)
        log.debug(fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for name, value in getattr(self, "extra_headers", {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            return self._json(200, {"status": "ok", **self.info})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(size) if size else b""
        started = time.monotonic()
        self.audio_seconds = 0.0
        self.extra_headers = {}
        try:
            with self.lock:
                before = _gpu_begin()
                try:
                    status, payload, ctype = self._route(url.path, query, body)
                finally:
                    work = _gpu_end(before)
                    self.extra_headers = {"X-Audio-Seconds": f"{self.audio_seconds:.2f}"}
                    if work is not None:
                        self.extra_headers["X-Work-Bytes"] = str(work)
        except UnknownVoice as exc:
            return self._json(404, {"error": str(exc)})
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - reported to the caller and logged
            log.error("%s failed: %s\n%s", url.path, exc, traceback.format_exc())
            text = str(exc)
            failed = (507 if "out of memory" in text.lower() else 500, text)
        else:
            failed = None
        if failed is not None:
            # Out of the except block, the traceback and the request's
            # tensors it held are gone: give their memory back.
            _release()
            return self._json(failed[0], {"error": failed[1][:2000]})
        log.info("%s %d in %.2fs (%.1fs of audio, work %s)", url.path, status, time.monotonic() - started,
                 self.audio_seconds, self.extra_headers.get("X-Work-Bytes", "-"))
        if ctype == "application/json":
            return self._json(status, payload)
        self._send(status, payload, ctype)

    def _route(self, path: str, query: dict, body: bytes):
        family = self.info["family"]
        if path == "/transcribe" and family == "stt":
            wav = to_wav(body, query.get("suffix", ""))
            self.audio_seconds = _duration(wav)
            try:
                if self.worker.backend == "fwcommand":
                    return 200, self.worker.command.transcribe(wav, query), "application/json"
                result = self.worker.transcribe(wav, query.get("language") or None,
                                                query.get("timestamps", "1") not in ("0", "false"))
            finally:
                os.unlink(wav)
            return 200, result, "application/json"
        if path == "/speech" and family == "tts":
            req = json.loads(body or b"{}")
            text = str(req.get("input") or "")
            if not text.strip():
                raise ValueError("input must not be empty")
            audio = self.worker.speech(text, req.get("voice"), float(req.get("speed") or 1.0),
                                       req.get("language"), req.get("secondary_language"),
                                       req.get("secondary_terms"), req.get("native_terms"))
            return 200, audio, "audio/wav"
        if path == "/diarize" and family == "diarize":
            wav = to_wav(body, query.get("suffix", ""))
            self.audio_seconds = _duration(wav)
            try:
                return 200, self.worker.diarize(wav), "application/json"
            finally:
                os.unlink(wav)
        if path == "/voiceprint" and family == "voiceprint":
            lengths = [int(n) for n in (query.get("lengths") or "").split(",") if n.strip()]
            if not lengths:
                lengths = [len(body) // 4]
            self.audio_seconds = sum(lengths) / float(query.get("sample_rate") or SAMPLE_RATE)
            return 200, self.worker.embed(body, int(query.get("sample_rate") or SAMPLE_RATE), lengths), \
                "application/json"
        return 404, {"error": f"{path} is not served by a {family} worker"}, "application/json"


def download(family: str, backend: str, model: str) -> None:
    """Fetch the model's files into the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    if family == "tts" and backend == "xtts":
        if not OPTIONS.get("accept_license"):
            raise SystemExit("XTTS-v2 needs speech.accept_licenses: [tts/xtts-v2] in sallama's config")
        os.environ["COQUI_TOS_AGREED"] = "1"
        from TTS.utils.manage import ModelManager

        path = ModelManager(progress_bar=False).download_model(model)[0]
        print(f"downloaded {model} to {path}")
        return
    if family == "stt" and backend in ("whisper", "fwcommand"):
        repo = WHISPER_REPOS.get(model, model)
    elif family == "diarize" and backend == "nemotron":
        from pawn_diarize.core.diar_backends import resolve_nemotron_runtime_model_id

        repo = resolve_nemotron_runtime_model_id(model)
    else:
        repo = model
    path = snapshot_download(repo, token=os.environ.get("HF_TOKEN") or None)
    print(f"downloaded {repo} to {path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--backend", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--download", action="store_true")
    p.add_argument("--voices-dir", default="")
    p.add_argument("--accept-license", action="store_true")
    args = p.parse_args(argv)
    OPTIONS.update(voices_dir=args.voices_dir, accept_license=args.accept_license)
    # parakeet's engines would send the work back to sallama.
    os.environ.pop("PAWN_MODELS__SPEECH_SERVER", None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.download:
        download(args.family, args.backend, args.model)
        return 0
    device = args.device
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("CUDA is not available in this process; out of memory or no GPU", file=sys.stderr)
            return 3
    started = time.monotonic()
    log.info("loading %s %s %s on %s", args.family, args.backend, args.model, device)
    Handler.worker = FAMILIES[args.family](args.backend, args.model, device)
    Handler.info = {"family": args.family, "backend": args.backend, "model": args.model, "device": device,
                    "load_seconds": round(time.monotonic() - started, 2)}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log.info("ready in %.1fs on port %d", time.monotonic() - started, args.port)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
