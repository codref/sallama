"""Model watch (M9, PLAN.md §8): once a day, is there a model that would serve
us better than one we use?

Public lists are fetched and matched here, against what the request log says
each model is used for. Each list is a source that may fail alone: its last
good copy stays in use, its age is shown, and it is asked again in an hour.

- ``tags``: the registry's manifest of each tag we have (a newer build).
- ``arena``: human votes, with error margins (lmarena-ai/leaderboard-dataset).
- ``benchmarks``: official Hugging Face leaderboards; mostly reported by the
  model's own maker, and never verified so far.
- ``gguf``: GGUF repositories in demand, with architecture and base model.
- ``speech``: the open ASR leaderboard (word error rate, English).
- ``embeddings``: MTEB results of the embedding models in demand.

What it says (``Finding.level``):

- ``update``: a newer build of a tag we have;
- ``better``: beats a model we use where somebody other than its maker
  compared them: Arena margins that do not overlap, or two sources, one of
  them independent;
- ``look``: a newer version of a model we use, or better on two or more
  benchmarks by its maker's word alone.

One self-reported score says nothing. Copies and fine-tunes count as their
base. A model must pass the gates first: this engine knows its architecture,
it fits these cards, and keeps the tools, images and context we use. Those
that do not are in ``held_back``, with the reason.

Privacy: no token, no account, and no list of our models leaves this machine,
except that the registry a tag came from is asked about that tag, as ``pull``
does. ``watch: off`` stops it all. Nothing is pulled or replaced by itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote

import httpx

from . import engines, modules, speech
from .pull import registry_base
from .store import MT_MANIFEST

log = logging.getLogger(__name__)

HF = "https://huggingface.co"
ROWS = "https://datasets-server.huggingface.co/rows"
MTEB_API = "https://api.github.com/repos/embeddings-benchmark/results/contents/results"
MTEB_RAW = "https://raw.githubusercontent.com/embeddings-benchmark/results/main/results"

DAY = 86400.0
FIRST = 10 * 60.0  # after the first start: let the server settle
JITTER = 3600.0  # around a day later, so that not everybody asks at once
RETRY = 3600.0  # a source that failed is asked again after this
TIMEOUT = 15.0  # a page (the dataset server sometimes hangs, and answers the next time)
TRIES = 2
GB = 10**9
USED_DAYS = 14  # of the request log: what we use

# Official leaderboards worth comparing on; the points that make a difference.
BENCHMARKS = {
    "Idavidrein/gpqa": ("GPQA", 2.0), "TIGER-Lab/MMLU-Pro": ("MMLU-Pro", 1.0), "cais/hle": ("HLE", 2.0),
    "SWE-bench/SWE-bench_Verified": ("SWE-bench Verified", 2.0), "ScaleAI/SWE-bench_Pro": ("SWE-bench Pro", 2.0),
    "harborframework/terminal-bench-2.0": ("Terminal-Bench 2", 2.0), "allenai/IFBench_test": ("IFBench", 2.0),
    "MathArena/aime_2026": ("AIME 2026", 3.0), "MMMU/MMMU_Pro": ("MMMU-Pro (images)", 2.0),
}
ASR = "hf-audio/open-asr-leaderboard"
ASR_OWNER = "open-asr-leaderboard"  # rows measured by the leaderboard itself
ASR_POINTS = 0.5  # word error rate
MTEB_TASKS = ("NFCorpus", "SciFact", "ArguAna", "FiQA2018", "BelebeleRetrieval")
MTEB_MODELS = 25  # asked about in one run; results are kept, so it catches up
MTEB_KEEP = 30 * DAY
MTEB_GAIN, MTEB_COMMON = 0.02, 4  # better by this on average, over so many tasks both have

ROOM = int(2.0 * GB)  # beyond the weights: KV at 32k, buffers, CUDA (bonsai 1.9, gemma4:26b 2.8 over two cards)
RAM_SHARE = 0.7  # of a mixture-of-experts model that may live in RAM
MIN_DOWNLOADS = 10_000
SHORTLIST = 12  # candidates whose files are looked at in one run

# Model names that say nothing of what they were made from: name -> Hugging
# Face model whose scores stand for it (more in ``watch.models``).
BASES = {
    "bonsai-2:27b": "Qwen/Qwen3.8-27B", "bonsai-2:9b": "Qwen/Qwen3.5-9B",
}


# ── names ────────────────────────────────────────────────────────────────────

_NOISE = {"gguf", "it", "instruct", "chat", "qat", "hf", "unquantized", "dequant", "latest", "base"}
_FORMAT = re.compile(r"\b(bf16|fp16|f16|fp8|nvfp4|int4|int8|q\d_\w+)\b")
_SIZE = re.compile(r"(?:\d+x)?(\d+(?:\.\d+)?)([bm])")
_MOE = re.compile(r"a\d+(?:\.\d+)?b")
_QUANT = re.compile(r"((?:ud-)?(?:iq|q|pq|ptq)\d\w*|nvfp4)$", re.I)


def tokens(name: str) -> list[str]:
    """"google/gemma-4-26B-A4B-it" -> gemma, 4, 26b, a4b."""
    text = _FORMAT.sub(" ", re.sub(r"\([^)]*\)", " ", name.rsplit("/", 1)[-1].lower()))
    text = re.sub(r"(?<=[a-z])(?=\d)", " ", re.sub(r"\b(a|e)(\d+(?:\.\d+)?b)\b", r"\1_\2", text))
    text = re.sub(r"(a|e)_ ?(\d)", r"\1\2", text)
    return [t for t in re.split(r"[^a-z0-9.]+", text) if t and t not in _NOISE]


def key(name: str) -> str:
    """The same for every spelling of a model's name (Arena's, Hugging Face's, Ollama's)."""
    return "".join(tokens(name))


@dataclass(frozen=True)
class Version:
    family: str
    number: tuple[int, ...]
    size: float  # billions of parameters, from the name
    words: int = 0  # besides the family


def version(name: str) -> Version | None:
    """"Ternary-Bonsai-2.5-27B" -> bonsai, (2, 5), 27. None for names that do
    not read as family, version, size, and for "merges" of several."""
    words, number, size = [], None, 0.0
    for t in tokens(name):
        if m := _SIZE.fullmatch(t):
            size = size or float(m[1]) / (1000 if m[2] == "m" else 1)
        elif re.fullmatch(r"e\d+(?:\.\d+)?b", t):  # gemma's e4b
            size = size or float(t[1:-1])
        elif _MOE.fullmatch(t):
            continue
        elif re.fullmatch(r"\d+(\.\d+)*", t):
            if number is not None:
                return None
            number = tuple(int(x) for x in t.split("."))
        elif number is not None or size:
            return None  # words after the version: somebody's fine-tune
        else:
            words.append(t)
    if not words or number is None or not size:
        return None
    return Version(words[-1], number, size, len(words) - 1)


def successor(ours: Version | None, theirs: Version | None) -> bool:
    """A later version of the same family, about the same size."""
    return (ours is not None and theirs is not None and ours.family == theirs.family and theirs.words <= 1
            and theirs.number > ours.number and 0.65 <= theirs.size / ours.size <= 1.35)


# ── what we have ─────────────────────────────────────────────────────────────

@dataclass
class Ours:
    name: str
    kind: str
    size: int
    keys: set[str]
    version: Version | None = None
    base: str = ""  # what its scores really are of, when it is a compressed copy under a name of its own
    used: float = 0.0  # share of the time models were busy, lately
    requests: int = 0
    tools: float = 0.0
    vision: float = 0.0
    longest: int = 0  # tokens
    tok_s: float = 0.0


@dataclass
class Finding:
    id: str  # dismissing it silences this until the next version
    level: str  # update, better, look
    model: str  # ours
    candidate: str
    why: list[str]
    size: int = 0
    fit: str = ""
    pull: str = ""
    notes: list[str] = field(default_factory=list)
    kind: str = "completion"


# ── fetching ─────────────────────────────────────────────────────────────────

class Fetcher:
    """One request at a time, with a short timeout and a second try."""

    def __init__(self, client: httpx.AsyncClient, pause: float = 1.0):
        self.client, self.pause = client, pause

    async def get(self, url: str, params=None, headers=None) -> httpx.Response:
        for left in reversed(range(TRIES)):
            try:
                resp = await self.client.get(url, params=params, headers=headers, timeout=TIMEOUT)
                if resp.status_code < 500 and resp.status_code != 429:
                    resp.raise_for_status()
                    return resp
                error = f"HTTP {resp.status_code}"
            except httpx.TransportError as exc:
                error = str(exc) or type(exc).__name__
            if left:
                await asyncio.sleep(self.pause)
        raise RuntimeError(f"{httpx.URL(url).host}: {error}")

    async def json(self, url: str, params=None):
        return (await self.get(url, params)).json()


async def fetch_arena(f: Fetcher) -> list[dict]:
    """The overall text ranking, style of the answer discounted."""
    out, offset = {}, 0
    while offset < 1000:
        page = await f.json(ROWS, {"dataset": "lmarena-ai/leaderboard-dataset", "config": "text_style_control",
                                   "split": "latest", "offset": offset, "length": 100})
        rows = [r["row"] for r in page["rows"]]
        for r in rows:
            if r["category"] == "overall" and r["license"].lower() != "proprietary":
                k = key(r["model_name"])
                if k not in out or r["vote_count"] > out[k]["votes"]:  # the same model at two efforts, or two dates
                    out[k] = {"key": k, "name": r["model_name"], "rating": r["rating"], "low": r["rating_lower"],
                              "high": r["rating_upper"], "votes": r["vote_count"]}
        if len(rows) < 100 or rows[-1]["category"] != "overall":
            break
        offset += 100
    if not out:
        raise RuntimeError("the arena list came back empty")
    return list(out.values())


def _scores(rows: list[dict]) -> list[dict]:
    return [{"model": r["modelId"], "key": key(r["modelId"]), "value": float(r["value"]),
             "source": (r.get("source") or {}).get("name") or "its maker",
             "outside": bool((r.get("source") or {}).get("isExternal")), "low": bool(r.get("lower_is_better"))}
            for r in rows if isinstance(r.get("value"), (int, float))]


async def fetch_benchmarks(f: Fetcher) -> dict:
    out, errors = {}, []
    for name in BENCHMARKS:
        try:
            out[name] = _scores(await f.json(f"{HF}/api/datasets/{name}/leaderboard"))
        except (RuntimeError, httpx.HTTPError, KeyError, ValueError) as exc:
            errors.append(f"{BENCHMARKS[name][0]}: {exc}")
    if len(errors) > len(BENCHMARKS) // 2:
        raise RuntimeError("; ".join(errors[:3]))
    return out


async def fetch_speech(f: Fetcher) -> list[dict]:
    return _scores(await f.json(f"{HF}/api/datasets/{ASR}/leaderboard"))


def _repo(raw: dict) -> dict:
    g, card = raw.get("gguf") or {}, raw.get("cardData") or {}
    base = card.get("base_model")
    base = base[0] if isinstance(base, list) and base else base
    return {"id": raw["id"], "arch": g.get("architecture") or "", "ctx": g.get("context_length") or 0,
            "tools": "tools" in (g.get("chat_template") or ""), "base": base if isinstance(base, str) else "",
            "license": str(card.get("license") or ""), "downloads": raw.get("downloads") or 0,
            "created": (raw.get("createdAt") or "")[:10], "task": card.get("pipeline_tag") or raw.get("pipeline_tag") or ""}


async def fetch_gguf(f: Fetcher) -> list[dict]:
    out = {}
    wanted = [("expand[]", x) for x in ("gguf", "cardData", "downloads", "createdAt", "pipeline_tag")]
    for query in ({"filter": "gguf", "sort": "trendingScore"}, {"filter": "gguf", "sort": "downloads"},
                  {"filter": "gguf,feature-extraction", "sort": "downloads"},
                  {"filter": "gguf,sentence-similarity", "sort": "downloads"}):
        limit = "50" if "," in query["filter"] else "200"
        for raw in await f.json(f"{HF}/api/models", [*query.items(), ("limit", limit), *wanted]):
            out[raw["id"]] = _repo(raw)
    if not out:
        raise RuntimeError("no GGUF repositories listed")
    return list(out.values())


async def fetch_mteb(f: Fetcher, models: list[str], known: dict) -> dict:
    """{model: {"at", "tasks": {task: score}}}; a model without results has none."""
    out = {m: r for m, r in known.items() if time.time() - r["at"] < MTEB_KEEP}
    had = len(out)
    for model in [m for m in models if m not in out][:MTEB_MODELS]:
        folder, tasks = quote(model.replace("/", "__")), {}
        try:
            revisions = [x["name"] for x in await f.json(f"{MTEB_API}/{folder}") if x.get("type", "dir") == "dir"]
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                if len(out) > had:
                    break  # GitHub's hourly limit: keep these, the rest tomorrow
                raise RuntimeError(f"MTEB results: HTTP {exc.response.status_code} (GitHub answers 60 questions "
                                   "an hour without a login)") from None
            revisions = []
        for revision in revisions[-2:]:
            for task in MTEB_TASKS:
                try:
                    data = await f.json(f"{MTEB_RAW}/{folder}/{revision}/{task}.json")
                    values = [s["main_score"] for split in data["scores"].values() for s in split]
                    tasks[task] = sum(values) / len(values)
                except (httpx.HTTPStatusError, KeyError, ZeroDivisionError, TypeError):
                    continue
            if len(tasks) >= MTEB_COMMON:
                break
        out[model] = {"at": time.time(), "tasks": tasks}
    return out


# ── does it fit ──────────────────────────────────────────────────────────────

def quant_of(path: str) -> str:
    m = _QUANT.search(Path(path).name.removesuffix(".gguf"))
    return m[1] if m else ""


def grouped(files: list[dict]) -> list[dict]:
    """One entry per quantization: the parts of a split file together."""
    out: dict[str, int] = {}
    for x in files:
        name = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", x["path"])
        out[name] = out.get(name, 0) + x["size"]
    return [{"path": p, "size": n} for p, n in out.items()]


# Companions of a model, not models: projectors, draft heads, importance data.
_PART = re.compile(r"mmproj|(^|/)mtp[-/]|dflash|imatrix|engram|eagle|draft")


def bits(quant: str) -> int:
    m = re.search(r"\d", quant)
    return int(m[0]) if m else 0


def fit(size: int, moe: bool, cards: dict[int, int], ram: int) -> str:
    """Where a model of so many bytes would run; "" when it would not, usefully."""
    largest, need = max(cards.values(), default=0), size + ROOM
    if need <= largest:
        return "one GPU"
    if moe and need - largest <= min(ram, RAM_SHARE * size):
        return "one GPU, part of its experts in RAM (slower)"
    if need + GB <= sum(cards.values()):
        return "both GPUs"
    return ""


def choose_file(files: list[dict], moe: bool, cards: dict[int, int], ram: int, low_bit: bool) -> tuple[dict, str] | None:
    """The best file for these cards: {"path", "size"}, where it runs. Four
    bits or more, unless the model was made for fewer (``low_bit``)."""
    extra = min((x["size"] for x in files if "mmproj" in x["path"].lower()), default=0)
    options = []
    for x in grouped(files):
        name = x["path"].lower()
        q = quant_of(name)
        if not name.endswith(".gguf") or _PART.search(name) or not q or not low_bit and bits(q) < 4:
            continue
        where = fit(x["size"] + extra, moe, cards, ram)
        if where:
            options.append((where, x["size"], x))
    if not options:
        return None
    on_one = [o for o in options if o[0] == "one GPU"]
    # Fully on a card: the best quality that fits. Else the smallest.
    where, _, x = max(on_one, key=lambda o: o[1]) if on_one else min(options, key=lambda o: o[1])
    return {**x, "size": x["size"] + extra}, where


# ── comparing ────────────────────────────────────────────────────────────────

@dataclass
class Verdict:
    better: bool = False  # by somebody else's measure
    look: bool = False  # by its maker's
    worse: bool = False
    why: list[str] = field(default_factory=list)


def compare(ours: Ours, candidate: str, arena: list[dict], benchmarks: dict, *, images: bool = True) -> Verdict:
    """``candidate``'s scores (a ``key``) against ours, where both have one."""
    v = Verdict()
    votes = {r["key"]: r for r in arena}
    mine, its = next((votes[k] for k in ours.keys if k in votes), None), votes.get(candidate)
    arena_better = False
    if mine and its:
        arena_better, v.worse = its["low"] > mine["high"], its["high"] < mine["low"]
        if arena_better:
            v.why.append(f"Arena, human votes: {its['rating']:.0f} against {mine['rating']:.0f}, beyond the margins")
        elif not v.worse:
            v.why.append(f"Arena, human votes: about even ({its['rating']:.0f} against {mine['rating']:.0f})")
    ahead, behind, outside, sources = 0, 0, 0, set()
    for name, rows in benchmarks.items():
        title, points = BENCHMARKS.get(name, (name, 2.0))
        if not images and "images" in title:
            continue
        a, b = [next((r for r in rows if r["key"] in keys), None) for keys in (ours.keys, {candidate})]
        if a is None or b is None:
            continue
        gain = (a["value"] - b["value"]) if b["low"] else (b["value"] - a["value"])
        if abs(gain) < points:
            continue
        ahead, behind = ahead + (gain > 0), behind + (gain < 0)
        if gain > 0:
            outside += b["outside"]
            sources.add(b["source"])
            v.why.append(f"{title}: {b['value']:g} against {a['value']:g} "
                         f"({'measured by ' + b['source'] if b['outside'] else 'says its maker'})")
        else:
            v.why.append(f"{title}: behind, {b['value']:g} against {a['value']:g}")
    v.worse = v.worse or behind > ahead
    v.better = not v.worse and (arena_better or (ahead >= 2 and not behind and outside >= 1 and len(sources) >= 2))
    v.look = not v.worse and not v.better and ahead >= 2 and not behind
    return v


class Watch:
    def __init__(self, settings, store, manager, *, transport: httpx.AsyncBaseTransport | None = None,
                 pause: float = 1.0):
        self.settings, self.store, self.manager = settings, store, manager
        self.transport, self.pause = transport, pause
        self.path = settings.home / "watch.json"
        self.state = {"sources": {}, "findings": [], "held_back": [], "dismissed": {}, "trials": [], "at": 0.0}
        self.next_at = time.time() + FIRST
        self.running = False
        try:
            self.state.update(json.loads(self.path.read_text()))
            self.next_at = max(self.next_at, float(self.state.get("next_at") or 0))
        except (OSError, ValueError):
            pass

    # ── when ─────────────────────────────────────────────────────────────
    def due(self, now: float) -> bool:
        return self.settings.watch.enabled and not self.running and now >= self.next_at

    def _save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self.state))
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("cannot save the model watch: %s", exc)

    # ── a run ────────────────────────────────────────────────────────────
    async def run(self, *, everything: bool = True) -> dict:
        """Ask the sources (only those that failed last time, unless
        ``everything``), then compare."""
        if not self.settings.watch.enabled:
            raise ValueError("the model watch is off (sallama watch on)")
        if self.running:
            raise ValueError("a check is running already")
        self.running = True
        try:
            async with httpx.AsyncClient(follow_redirects=True, transport=self.transport) as client:
                f = Fetcher(client, self.pause)
                failed = await self._fetch(f, everything)
                ours = await asyncio.to_thread(self.ours)
                await self._judge(f, ours)
            now = time.time()
            self.state["at"] = now
            self.next_at = now + (RETRY if failed else DAY + random.uniform(-JITTER, JITTER))
            self.state["next_at"] = self.next_at
            self._save()
            for name in failed:
                log.warning("model watch: %s: %s", name, self.state["sources"][name]["error"])
            fresh = [x for x in self.findings() if x.get("new")]
            for x in fresh:
                log.info("model watch: %s for %s (%s): %s", x["candidate"], x["model"], x["level"], "; ".join(x["why"]))
        finally:
            self.running = False
        return self.report()

    async def _fetch(self, f: Fetcher, everything: bool) -> list[str]:
        """The names of the sources that failed."""
        sources, failed = self.state["sources"], []

        async def embeddings(f: Fetcher) -> dict:
            repos = (sources.get("gguf") or {}).get("data") or []
            wanted = {original(r): r["downloads"] for r in repos if is_embedding(r)}
            return await fetch_mteb(f, sorted(wanted, key=lambda m: -wanted[m]),
                                    (sources.get("embeddings") or {}).get("data") or {})

        for name, fetch in (("tags", self._tags), ("arena", fetch_arena), ("benchmarks", fetch_benchmarks),
                            ("gguf", fetch_gguf), ("speech", fetch_speech), ("embeddings", embeddings)):
            old = sources.get(name) or {}
            if not everything and not old.get("error") and old.get("at"):
                continue
            try:
                sources[name] = {"at": time.time(), "error": "", "data": await fetch(f)}
            except Exception as exc:  # a list changed its shape, or is down: the others still count
                sources[name] = {**old, "error": (str(exc) or type(exc).__name__)[:300], "failed_at": time.time()}
                failed.append(name)
        return failed

    async def _tags(self, f: Fetcher) -> dict:
        """{our tag: digest of the registry's manifest and its size, when it is another build}"""
        out, errors = {}, []
        for m in await asyncio.to_thread(self.store.list):
            if speech.is_speech(m) or modules.is_module(m):
                continue
            url = f"{registry_base(m.name, self.settings.registry)}/v2/{m.name.repository}/manifests/{m.name.tag}"
            try:
                data = (await f.get(url, headers={"Accept": MT_MANIFEST})).json()
                theirs = {x["digest"]: int(x.get("size") or 0) for x in data.get("layers") or []}
            except httpx.HTTPStatusError:
                continue  # made here, or withdrawn
            except (RuntimeError, ValueError, KeyError) as exc:
                errors.append(f"{m.name.display}: {exc}")
                continue
            mine = {layer.digest for layer in m.layers}
            if theirs and set(theirs) != mine:
                out[m.name.display] = {"digest": sorted(set(theirs) - mine or theirs)[0][7:19],
                                       "size": sum(theirs.values()),
                                       "download": sum(n for d, n in theirs.items() if d not in mine)}
        if errors:
            raise RuntimeError("; ".join(errors[:3]))
        return out

    # ── what we use ──────────────────────────────────────────────────────
    def ours(self) -> list[Ours]:
        """Installed models, the busiest first."""
        from .tuner import OURS as TRIAL

        usage = {}
        for u in self.manager.reqlog.usage(time.time() - USED_DAYS * DAY, but=TRIAL):
            usage[u["model"]] = u
        total = sum(u["busy_s"] or 0 for u in usage.values()) or 1.0
        out = []
        for m in self.store.list():
            name = m.name.display
            if modules.is_module(m):
                continue
            try:
                kind = self.manager.kind(m)
                meta = self.manager.metadata(m)
            except Exception:
                continue
            base = self.settings.watch.models.get(name) or BASES.get(name) or ""
            if kind in speech.FAMILIES:
                keys = {_speech_key(kind, speech.config(self.store, m).get("model") or name)}
            else:
                named = [name.replace(":", "-"), str(meta.get("general.name") or "")]
                parent = str(meta.get("general.base_model.0.repo_url") or "")
                # A fine-tune is not its parent; an embedder is not the chat model it grew from.
                if parent and not base and kind != "embedding" and _same_model(name, parent):
                    named.append(parent)
                keys = {key(n) for n in [*named, base] if n and len(tokens(n)) > 1}
            u = usage.get(name) or {}
            out.append(Ours(
                name, kind, m.size, keys, version(name.replace(":", "-")), base, (u.get("busy_s") or 0) / total,
                u.get("requests") or 0, u.get("tools") or 0.0, u.get("vision") or 0.0, u.get("longest") or 0,
                u.get("tok_s") or 0.0))
        return sorted(out, key=lambda o: (-o.used, -o.requests, -o.size))

    def _cards(self) -> tuple[dict[int, int], int]:
        gpus = self.manager._gpu_reader()
        ram = self.manager._ram_reader() or {}
        sch = self.settings.scheduler
        return ({g["index"]: int(g["total"]) for g in gpus},
                int(min(sch.offload_max_ram_bytes, max(0, (ram.get("total") or 0) - sch.ram_reserve_bytes)))
                if sch.offload == "auto" else 0)

    # ── findings ─────────────────────────────────────────────────────────
    def _data(self, name: str, empty):
        return (self.state["sources"].get(name) or {}).get("data") or empty

    async def _judge(self, f: Fetcher, ours: list[Ours]) -> None:
        found: list[Finding] = []
        held: list[dict] = []
        by_name = {o.name: o for o in ours}
        for tag, new in self._data("tags", {}).items():
            if tag in by_name:
                found.append(Finding(f"{tag}@{new['digest']}", "update", tag, tag, ["a newer build of this tag"],
                                     new["size"], "", tag, [f"{new['download'] / GB:.1f} GB to download"],
                                     by_name[tag].kind))
        await self._judge_chat(f, [o for o in ours if o.kind == "completion"], found, held)
        self._judge_speech([o for o in ours if o.kind == "stt"], found)
        self._judge_embeddings([o for o in ours if o.kind == "embedding"], found)
        old = {x["id"] for x in self.state["findings"]}
        order = {"update": 0, "better": 1, "look": 2}
        used = {o.name: i for i, o in enumerate(ours)}
        found.sort(key=lambda x: (order[x.level], used.get(x.model, 99)))
        self.state["findings"] = [{**asdict(x), "new": x.id not in old, "since": self._since(x.id)} for x in found]
        self.state["held_back"] = held

    def _since(self, finding: str) -> float:
        return next((x.get("since") for x in self.state["findings"] if x["id"] == finding), None) or time.time()

    def _wanted(self, ours: list[Ours]) -> list[Ours]:
        """Compared: models that did something lately; all of them while the log is new."""
        used = [o for o in ours if o.used >= 0.01]
        return used or ours

    async def _judge_chat(self, f: Fetcher, ours: list[Ours], found: list[Finding], held: list[dict]) -> None:
        repos = [r for r in self._data("gguf", []) if not is_embedding(r)]
        arena, benchmarks = self._data("arena", []), self._data("benchmarks", {})
        installed = set().union(*(o.keys for o in ours)) if ours else set()
        # Repositories of each model as published: copies of it, not fine-tunes.
        copies: dict[str, list[dict]] = defaultdict(list)
        own_name: list[dict] = []
        for r in repos:
            base = _root(r, repos)
            if key(r["id"]) == key(base):
                copies[key(base)].append(r)
            elif version(r["id"].rsplit("/", 1)[-1]) is not None:
                own_name.append(r)  # a compressed or retrained model under a name of its own
        picks: dict[tuple[str, str], tuple[Ours, list[dict], str, list[str], list[str]]] = {}
        for o in self._wanted(ours):
            for k, group in [*copies.items(), *((key(r["id"]), [r]) for r in own_name)]:
                if k in installed or not k:
                    continue
                top = max(group, key=lambda r: r["downloads"])
                if top["downloads"] < MIN_DOWNLOADS:
                    continue
                newer = successor(o.version, version(top["id"].rsplit("/", 1)[-1]))
                verdict = compare(o, k, arena, benchmarks, images=o.vision > 0 or not o.requests) \
                    if k in copies else Verdict()
                if verdict.worse or not (verdict.better or verdict.look or newer):
                    continue
                why = [f"a newer version of {o.name}"] if newer else []
                notes = []
                if o.base and verdict.why:
                    notes.append(f"{o.name} is compared by the scores of {o.base}, which it was made from")
                if (k, o.name) not in picks:
                    picks[(k, o.name)] = (o, sorted(group, key=lambda r: -r["downloads"]),
                                          "better" if verdict.better else "look", why + verdict.why, notes)
        ranked = sorted(picks.items(), key=lambda kv: (kv[1][2] != "better", "newer" not in " ".join(kv[1][3]),
                                                       -kv[1][0].used))
        cards, ram = await asyncio.to_thread(self._cards)
        files: dict[str, list[dict]] = {}
        said = set()
        for (k, _), (o, group, level, why, notes) in ranked:
            if k in said:  # once, for the model we use most
                continue
            said.add(k)
            reason, chosen = "no repository could be read", None
            for r in group[:3]:
                reason = self._gate(r, o)
                if reason:
                    continue
                if r["id"] not in files:
                    if len(files) >= SHORTLIST:
                        reason = "not looked at: too many candidates today"
                        break
                    try:
                        tree = await f.json(f"{HF}/api/models/{r['id']}/tree/main", {"recursive": "true"})
                        files[r["id"]] = [{"path": x["path"], "size": int(x.get("size") or 0)} for x in tree
                                          if x.get("type") == "file"]
                    except (RuntimeError, httpx.HTTPError, KeyError, ValueError) as exc:
                        reason = f"its files could not be listed: {exc}"
                        continue
                low = bool(re.search(r"ternary|bitnet|1[._]?58|1-?bit", r["id"].lower()))
                moe = any(_MOE.fullmatch(t) for t in tokens(r["id"]))
                chosen = choose_file(files[r["id"]], moe, cards, ram, low)
                if chosen is None:
                    reason = "too large for these cards at 4 bits or more"
                    continue
                if o.vision > 0.02 and not any("mmproj" in x["path"].lower() for x in files[r["id"]]):
                    reason, chosen = f"no images, which {o.name} is used for", None
                    continue
                break
            if chosen is None:
                held.append({"model": o.name, "candidate": group[0]["id"], "level": level, "why": why, "reason": reason})
                continue
            file, where = chosen
            if level == "better" and where != "one GPU" and fit(o.size, False, cards, 0) == "one GPU":
                level = "look"
                notes = [*notes, f"larger than {o.name}, which fits on one GPU"]
            license_ = r["license"].lower()
            if license_ in ("other", "") or "nc" in license_.split("-"):
                notes = [*notes, "read its licence first" if "nc" not in license_.split("-")
                         else f"licence: {r['license']}, not for commercial use"]
            found.append(Finding(k, level, o.name, r["id"], why, file["size"], where,
                                 f"hf.co/{r['id']}:{quant_of(file['path'])}", notes))

    def _gate(self, r: dict, o: Ours) -> str:
        """Why this repository is no replacement for ``o``; "" when it may be."""
        root = Path(self.settings.engine.llama_server).parent
        if r["arch"] and not engines.knows(root, r["arch"]):
            return f"needs an engine update (architecture {r['arch']})"
        if r["ctx"] and r["ctx"] < max(o.longest, 8192):
            return f"context of {r['ctx']} tokens; {o.name} has had {o.longest}"
        if o.tools > 0.02 and not r["tools"]:
            return f"no tools in its chat template, which {o.name} is used with"
        return ""

    def _judge_speech(self, ours: list[Ours], found: list[Finding]) -> None:
        """Only scores measured by the leaderboard itself count."""
        rows = [r for r in self._data("speech", []) if r["source"] == ASR_OWNER]
        for o in self._wanted(ours):
            mine = next((r for r in rows if r["key"] in o.keys), None)
            if mine is None:
                continue
            for r in sorted(rows, key=lambda r: r["value"]):
                runs = next((n for n, e in speech.CATALOG.items() if _speech_key(e["family"], e["model"]) == r["key"]), None)
                if mine["value"] - r["value"] < ASR_POINTS or r["key"] in {k for x in ours for k in x.keys}:
                    continue
                found.append(Finding(
                    r["key"], "better" if runs else "look", o.name, r["model"],
                    [f"open ASR leaderboard: {r['value']:g}% of words wrong against {mine['value']:g}% (English)"],
                    pull=runs or "", kind="stt", notes=[] if runs else ["sallama has no worker for it yet"]))
                break  # the best one is enough

    def _judge_embeddings(self, ours: list[Ours], found: list[Finding]) -> None:
        results = self._data("embeddings", {})
        repos = {original(r): r for r in self._data("gguf", []) if is_embedding(r)}
        root = Path(self.settings.engine.llama_server).parent
        for o in self._wanted(ours):
            mine = next((v["tasks"] for m, v in results.items() if key(m) in o.keys), None)
            if not mine:
                continue
            best = None
            for model, v in results.items():
                common = [t for t in mine if t in v["tasks"]]
                r = repos.get(model)
                if key(model) in o.keys or len(common) < MTEB_COMMON or r is None or not engines.knows(root, r["arch"]):
                    continue
                gain = sum(v["tasks"][t] - mine[t] for t in common) / len(common)
                if gain >= MTEB_GAIN and (best is None or gain > best[0]):
                    best = (gain, model, r, common, v)
            if best is None:
                continue
            _, model, r, common, v = best
            its, was = (sum(d[t] for t in common) / len(common) for d in (v["tasks"], mine))
            notes = ["changing it means computing every stored vector again"]
            if "nc" in r["license"].lower().split("-"):
                notes.append(f"licence: {r['license']}, not for commercial use")
            found.append(Finding(key(model), "look", o.name, r["id"],
                                 [f"MTEB, {len(common)} retrieval tasks: {its:.3f} on average against {was:.3f}"],
                                 pull=f"hf.co/{r['id']}", notes=notes, kind="embedding"))

    # ── telling ──────────────────────────────────────────────────────────
    def findings(self, dismissed: bool = False) -> list[dict]:
        return [x for x in self.state["findings"] if dismissed or x["id"] not in self.state["dismissed"]]

    def dismiss(self, what: str) -> list[str]:
        """By number as listed, finding id, candidate or one of our models."""
        shown = self.findings()
        chosen = [x for i, x in enumerate(shown, 1) if what in (str(i), x["id"], x["candidate"], x["model"])]
        if not chosen:
            raise ValueError(f"nothing found under {what!r}")
        for x in chosen:
            self.state["dismissed"][x["id"]] = time.time()
        self._save()
        return [x["candidate"] for x in chosen]

    def pair(self, candidate: str, against: str | None = None) -> tuple[str, str]:
        """What a trial compares: a finding (by number or name) with the model
        it is for, or any model with ``against``."""
        for i, x in enumerate(self.findings(), 1):
            if candidate in (str(i), x["id"], x["candidate"], x["pull"]) and x["pull"]:
                return x["pull"], against or x["model"]
        if not candidate or candidate.isdigit():
            raise ValueError(f"nothing to try under {candidate!r}")
        if not against:
            raise ValueError("say which of our models to compare it with (--against MODEL)")
        return candidate, against

    def restore(self) -> int:
        n = len(self.state["dismissed"])
        self.state["dismissed"] = {}
        self._save()
        return n

    def add_trial(self, trial: dict) -> None:
        self.state["trials"] = [*self.state["trials"][-19:], trial]
        self._save()

    def report(self) -> dict:
        now = time.time()
        return {"enabled": self.settings.watch.enabled, "running": self.running, "at": self.state["at"],
                "next_at": self.next_at if self.settings.watch.enabled else None,
                "findings": self.findings(), "dismissed": len(self.state["dismissed"]),
                "held_back": self.state["held_back"], "trials": self.state["trials"],
                "samples": self.settings.watch.samples,
                "sources": {n: {"age": now - s["at"] if s.get("at") else None, "error": s.get("error") or ""}
                            for n, s in self.state["sources"].items()}}


# ── repositories ─────────────────────────────────────────────────────────────

def is_embedding(r: dict) -> bool:
    return r["task"] in ("feature-extraction", "sentence-similarity") or "embed" in r["id"].lower()


def original(r: dict) -> str:
    """The model a GGUF repository of an embedder holds (its card often names the chat model it grew from)."""
    return r["base"] if r["base"] and key(r["base"]) == key(r["id"]) else re.sub(r"[-_]gguf$", "", r["id"], flags=re.I)


def _root(r: dict, repos: list[dict]) -> str:
    """The first model a repository was made from, through copies of copies."""
    by_id, name = {x["id"]: x for x in repos}, r["base"] or r["id"]
    for _ in range(4):
        up = by_id.get(name)
        if up is None or not up["base"] or up["base"] == name:
            break
        name = up["base"]
    return name


def _speech_key(family: str, loads: str) -> str:
    """What a speech worker loads, as leaderboards name it: "large-v3" is a Whisper."""
    return key(loads if "/" in loads or family != "stt" else f"whisper-{loads}")


def _same_model(name: str, parent: str) -> bool:
    """gemma4:26b and google/gemma-4-26B-A4B: the first is the second, tuned
    by its own maker to follow instructions. (d3:4b and Qwen3.5-4B are not.)"""
    a, b = version(name.replace(":", "-")), version(parent)
    return a is not None and b is not None and a.family == b.family and a.number == b.number
