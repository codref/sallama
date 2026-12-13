"""Audio for speech requests: one decode, its length, and cutting long
recordings at silences (M4b).

Uploads are decoded once here to 16 kHz mono 16-bit WAV (the workers'
input), which gives the exact length the scheduler places by. A long
transcription is cut near every ``chunk_seconds`` at the middle of a silence
(ffmpeg ``silencedetect``), so no word is split; the chunks are plain slices
of the PCM. The results are joined with their timestamps moved by each
chunk's start. No numpy: sallm-server's environment does not have it.
"""

from __future__ import annotations

import asyncio
import io
import re
import wave

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
SEARCH_SECONDS = 15.0  # how far from a boundary a silence may be
_SILENCE = re.compile(r"silence_(start|end): (-?[0-9.]+)")


class AudioError(ValueError):
    pass


async def _ffmpeg(args: list[str], data: bytes) -> tuple[bytes, bytes, int]:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", *args,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(data)
    return out, err, proc.returncode or 0


async def decode(data: bytes) -> bytes:
    """Any audio ffmpeg reads -> raw 16 kHz mono s16le PCM."""
    out, err, code = await _ffmpeg(
        ["-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"], data)
    if code != 0:
        raise AudioError("cannot decode audio: " + err.decode(errors="replace").strip()[-300:])
    if not out:
        raise AudioError("the file has no audio")
    return out


def to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def seconds_of(pcm: bytes) -> float:
    return len(pcm) / BYTES_PER_SECOND


def parse_silences(log: str) -> list[tuple[float, float]]:
    """``silencedetect`` stderr -> [(start, end)] in seconds."""
    out, start = [], None
    for kind, value in _SILENCE.findall(log):
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            out.append((start, float(value)))
            start = None
    return out


async def silences(pcm: bytes, *, noise_db: int = -35, min_seconds: float = 0.3) -> list[tuple[float, float]]:
    _, err, code = await _ffmpeg(
        ["-loglevel", "info", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
         "-af", f"silencedetect=n={noise_db}dB:d={min_seconds}", "-f", "null", "-"], pcm)
    return parse_silences(err.decode(errors="replace")) if code == 0 else []


def cut_points(total: float, chunk: float, quiet: list[tuple[float, float]],
               search: float = SEARCH_SECONDS) -> list[float]:
    """Where to cut a recording of ``total`` seconds into ~``chunk``-second
    pieces: the middle of the silence nearest each boundary (within
    ``search`` seconds), else the boundary itself. The last piece is never
    shorter than a quarter chunk (it joins the one before)."""
    cuts: list[float] = []
    last = 0.0
    target = chunk
    while total - target > chunk / 4:
        mids = [(a + b) / 2 for a, b in quiet if abs((a + b) / 2 - target) <= search and (a + b) / 2 > last + 1]
        cut = min(mids, key=lambda m: abs(m - target)) if mids else target
        cuts.append(round(cut, 3))
        last = cut
        target = cut + chunk
    return cuts


def slices(pcm: bytes, cuts: list[float]) -> list[tuple[float, bytes]]:
    """(start seconds, PCM) per piece."""
    bounds = [0, *(int(c * SAMPLE_RATE) * 2 for c in cuts), len(pcm)]
    return [(bounds[i] / BYTES_PER_SECOND, pcm[bounds[i]:bounds[i + 1]]) for i in range(len(bounds) - 1)]


def _shift(items: list, offset: float) -> list:
    out = []
    for item in items or []:
        if isinstance(item, dict):
            item = dict(item)
            for key in ("start", "end"):
                if isinstance(item.get(key), (int, float)):
                    item[key] = round(item[key] + offset, 3)
        out.append(item)
    return out


def merge(parts: list[tuple[float, dict]]) -> dict:
    """Join per-piece transcriptions (parakeet's schema) in order."""
    parts = sorted(parts, key=lambda p: p[0])
    out: dict = {"text": " ".join(str(r.get("text") or "").strip() for _, r in parts if r.get("text")).strip()}
    for key in ("word_timestamps", "segment_timestamps", "char_timestamps"):
        if any(key in r for _, r in parts):
            out[key] = [x for start, r in parts for x in _shift(r.get(key) or [], start)]
    out["duration"] = round(sum(float(r.get("duration") or 0.0) for _, r in parts), 3)
    langs = [r.get("language") for _, r in parts if r.get("language")]
    out["language"] = max(set(langs), key=langs.count) if langs else ""
    return out
