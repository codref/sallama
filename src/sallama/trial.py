"""Trying a model the watch found next to the one it would replace (M9).

Only when asked (``sallama watch trial``). Both models answer the same
questions, one after the other, at ``batch`` priority, so real requests go
first. Questions come from two places:

- a small set with answers a program can check: arithmetic, extraction,
  following a format, a tool call, finding a line in a long text. It is far
  too small to rank two good models; it shows a broken one: a bad
  quantization, a wrong template, tools that do not work;
- your own last requests, if ``watch.samples`` keeps some. Those answers are
  written side by side for a person to read. No model judges them.

Measured for both: load time, GPU memory, reading and writing speed. The
result goes to ``<home>/trials/``, readable by this user only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import statistics
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

from .names import ModelName
from .pull import pull
from .scheduler import RequestInfo, current_request
from .store import ModelNotFound
from .tuner import OURS

log = logging.getLogger(__name__)

PATH = "/v1/chat/completions"
MAX_TOKENS = 3000  # room to think first
SAMPLE_TOKENS = 8000  # for your own requests, when they set no limit
BUDGET = 600.0  # seconds of questions per model
MAX_BODY = 256 * 1024  # a larger request (images, mostly) is not kept as a sample
SPARE_DISK = 20 * 10**9  # left free after a pull


# ── samples ──────────────────────────────────────────────────────────────────

class Samples:
    """The last ``keep`` chat requests that were answered, text included.
    Off unless asked for: this is the only place sallama writes prompts."""

    KEYS = ("messages", "tools", "tool_choice", "response_format", "temperature", "top_p", "max_tokens",
            "max_completion_tokens", "chat_template_kwargs")

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def read(self) -> list[dict]:
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def add(self, model: str, body: dict, keep: int) -> None:
        if not isinstance(body.get("messages"), list) or keep < 1:
            return
        line = json.dumps({"at": time.time(), "model": model, "body": {k: body[k] for k in self.KEYS if k in body}},
                          ensure_ascii=False)
        if len(line) > MAX_BODY:
            return
        with self._lock:
            kept = [json.dumps(x, ensure_ascii=False) for x in self.read()][-(keep - 1):] if keep > 1 else []
            self._write([*kept, line])

    def clear(self) -> int:
        with self._lock:
            n = len(self.read())
            self.path.unlink(missing_ok=True)
        return n

    def _write(self, lines: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.unlink(missing_ok=True)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, self.path)


# ── questions with one right answer ──────────────────────────────────────────

def _ask(text: str, **more) -> dict:
    return {"messages": [{"role": "user", "content": text}], **more}


def _has(*wanted: str):
    def check(message: dict) -> bool:
        text = re.sub(r"[*_`,]", "", message.get("content") or "").lower()
        return all(re.search(rf"(?<![\w.]){re.escape(w.lower())}(?![\w]|\.\d)", text) for w in wanted)
    return check


def _json(wanted: dict):
    def check(message: dict) -> bool:
        m = re.search(r"\{.*\}", message.get("content") or "", re.S)
        try:
            return m is not None and json.loads(m[0]) == wanted
        except ValueError:
            return False
    return check


def _called(name: str, **wanted):
    def check(message: dict) -> bool:
        for call in message.get("tool_calls") or []:
            f = call.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "{}")
            except ValueError:
                return False
            if f.get("name") == name and all(str(args.get(k, "")).lower() == str(v).lower() for k, v in wanted.items()):
                return True
        return False
    return check


def _tool(name: str, about: str, **params) -> dict:
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
        "required": list(params)}}}


_TOOLS = [_tool("get_weather", "Current weather in a city", city="city name, in English"),
          _tool("send_message", "Send a text message to a contact", contact="who", text="what to say")]
_LEDGER = "\n".join(f"Room {100 + i}: {(i * 7919) % 97} chairs, {(i * 104729) % 13} tables, checked by "
                    f"{('Ada', 'Bruno', 'Carla', 'Dario')[i % 4]}." for i in range(260))

QUESTIONS: list[tuple[str, dict, object]] = [
    ("arithmetic", _ask("What is 47 * 83 - 1290? Answer with the number only."), _has("2611")),
    ("word problem", _ask("A train leaves at 14:35 and arrives at 17:10. It stops for 12 minutes in total. How many "
                          "minutes was it moving? Answer with the number only."), _has("143")),
    ("logic", _ask("Anna is older than Bea. Carl is younger than Bea. Dora is older than Anna. Who is the second "
                   "oldest? Answer with the name only."), _has("Anna")),
    ("code reading", _ask("What does this Python print? Answer with the output only.\n\n"
                          "x = [3, 1, 2]\ny = sorted(x)\nx.append(len(y))\nprint(sum(x) * y[0])"), _has("9")),
    ("extraction", _ask('From this text, reply with only a JSON object with the keys "name", "city" and "amount" (a '
                        "number): 'Invoice for Marta Rossi, living in Turin, total due 249.50 euro.'"),
     _json({"name": "Marta Rossi", "city": "Turin", "amount": 249.5})),
    ("format", _ask("List the first four prime numbers in increasing order, separated by semicolons, without spaces "
                    "and with nothing else."), lambda m: (m.get("content") or "").strip().rstrip(".") == "2;3;5;7"),
    ("Italian", _ask("Rispondi con una sola parola: qual è il contrario di 'vuoto'?"), _has("pieno")),
    ("tool call", _ask("What's the weather like in Rome right now?", tools=_TOOLS), _called("get_weather", city="Rome")),
    ("no tool needed", _ask("What is 6 times 7? Answer directly.", tools=_TOOLS),
     lambda m: not m.get("tool_calls") and _has("42")(m)),
    ("long text", _ask(f"{_LEDGER}\n\nHow many chairs are in room 287? Answer with the number only."),
     _has(str((187 * 7919) % 97))),
]


# ── a trial ──────────────────────────────────────────────────────────────────

class Trial:
    def __init__(self, settings, store, manager, samples: Samples):
        self.settings, self.store, self.manager, self.samples = settings, store, manager, samples
        self.running = False

    async def run(self, candidate: str, ours: str, *, client=None) -> AsyncIterator[dict]:
        """Progress as ``pull`` reports it, then {"result": ...}."""
        if self.running:
            raise ValueError("a trial is running already")
        self.running = True
        try:
            name = ModelName.parse(candidate).display
            ours = self.store.get(ours).name.display
            if name == ours:
                raise ValueError(f"{name} cannot be tried against itself")
            try:
                self.store.get(name)
            except ModelNotFound:
                async for event in pull(self.store, name, registry=self.settings.registry, client=client,
                                        speech_settings=self.settings.speech, settings=self.settings):
                    total = event.get("total") or 0
                    if total and shutil.disk_usage(self.store.root).free - (total - event.get("completed", 0)) \
                            < SPARE_DISK:
                        raise ValueError(f"not enough disk for {name}: {SPARE_DISK // 10**9} GB must stay free")
                    yield event
            for n in (ours, name):
                if self.manager.kind(self.store.get(n)) != "completion":
                    raise ValueError(f"{n} is not a chat model: only those can be tried")
            samples = self.samples.read()
            sides = {}
            for n in (ours, name):
                sides[n] = side = {"model": n, "answers": [], "samples": []}
                async for status in self._side(n, side, samples):
                    yield {"status": status}
            result = summary(sides[ours], sides[name], len(samples))
            result["file"] = str(self._write(result, sides[ours], sides[name], samples))
            yield {"result": result}
        finally:
            self.running = False

    async def _side(self, name: str, side: dict, samples: list[dict]) -> AsyncIterator[str]:
        model = self.store.get(name)
        was_loaded = any(i.model.name.display == name for i in self.manager.running())
        started = time.monotonic()
        yield f"{name}: loading"
        first = await self._one(name, _ask("Say hello.", max_tokens=8))
        if "error" in first:
            raise RuntimeError(f"{name} does not run: {first['error']}")
        side["load_s"] = None if was_loaded else first["load_s"]
        side["vram"] = sum(self.manager.gpu_bytes(name).values())
        side["device"] = first["device"]
        side["size"] = model.size
        end = started + BUDGET
        for title, body, check in QUESTIONS:
            if time.monotonic() > end:
                break
            yield f"{name}: {title}"
            r = await self._one(name, {"temperature": 0, "max_tokens": MAX_TOKENS, **body})
            side["answers"].append({**r, "title": title, "ok": "error" not in r and bool(check(r["message"]))})
        for i, s in enumerate(samples, 1):
            if time.monotonic() > end:
                break
            yield f"{name}: your request {i} of {len(samples)}"
            r = await self._one(name, {"max_tokens": SAMPLE_TOKENS, **s["body"]})
            side["samples"].append({**r, "ok": sound(s["body"], r)})
        if not was_loaded:
            await self.manager.unload_all(name)

    async def _one(self, name: str, body: dict) -> dict:
        info = RequestInfo(client=OURS, header="batch", no_substitute=True)
        token = current_request.set(info)
        at = time.time()
        try:
            async with self.manager.use(name, "5m") as lease:
                engine = lease.engine
                started = time.monotonic()
                reply = await engine.request(PATH, lease.body({**body, "model": name, "stream": False}))
                took = time.monotonic() - started
                load_s = engine.load_seconds if engine.loaded_at >= at else 0.0
                device = lease.loaded.spec.device or "auto"
            t = reply.get("timings") or {}
            choice = (reply.get("choices") or [{}])[0]
            return {"message": choice.get("message") or {}, "end": choice.get("finish_reason") or "", "seconds": took,
                    "load_s": load_s, "device": device, "read": (t.get("prompt_n") or 0, t.get("prompt_ms") or 0.0),
                    "written": (t.get("predicted_n") or 0, t.get("predicted_ms") or 0.0)}
        except Exception as exc:
            return {"error": (str(exc) or type(exc).__name__)[:300], "message": {}, "seconds": time.time() - at}
        finally:
            current_request.reset(token)

    def _write(self, result: dict, ours: dict, theirs: dict, samples: list[dict]) -> Path:
        folder = self.settings.home / "trials"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", theirs["model"])
        path = folder / f"{time.strftime('%Y-%m-%d-%H%M%S')}-{safe}.md"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(markdown(result, ours, theirs, samples))
        return path


def sound(body: dict, r: dict) -> bool:
    """What a program can say of an answer to a real request: there is one,
    its tool calls name tools it was given with readable arguments, and it is
    JSON where JSON was asked for."""
    message = r.get("message") or {}
    calls = message.get("tool_calls") or []
    if "error" in r or not (calls or (message.get("content") or "").strip()):
        return False
    names = {(t.get("function") or {}).get("name") for t in body.get("tools") or []}
    try:
        for c in calls:
            json.loads(c["function"].get("arguments") or "{}")
            if c["function"].get("name") not in names:
                return False
        if (body.get("response_format") or {}).get("type") in ("json_object", "json_schema") and not calls:
            json.loads(message["content"])
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _speed(rows: list[dict], key: str) -> float | None:
    """Tokens a second. Writing: the median. Reading: the longest prompt read,
    the short ones say more about starting than about reading."""
    done = [r[key] for r in rows if key in r and r[key][1] > 0]
    if not done:
        return None
    if key == "read":
        tokens, ms = max(done)
        return round(1000 * tokens / ms, 1)
    return round(statistics.median(1000 * n / ms for n, ms in done), 1)


def summary(ours: dict, theirs: dict, samples: int) -> dict:
    out = {"at": time.time(), "samples": samples}
    for label, side in (("ours", ours), ("candidate", theirs)):
        rows = [*side["answers"], *side["samples"]]
        out[label] = {
            "model": side["model"], "right": sum(r["ok"] for r in side["answers"]), "asked": len(side["answers"]),
            "wrong": [r["title"] for r in side["answers"] if not r["ok"]],
            "sound": sum(r["ok"] for r in side["samples"]), "samples": len(side["samples"]),
            "read_tok_s": _speed(rows, "read"), "write_tok_s": _speed(rows, "written"),
            "seconds": round(sum(r["seconds"] for r in rows), 1),
            "load_s": round(side["load_s"], 1) if side["load_s"] is not None else None,
            "vram": side["vram"], "device": side["device"], "size": side["size"]}
    return out


def _shown(r: dict) -> str:
    if "error" in r:
        return f"(failed: {r['error']})"
    calls = [f"calls {c['function'].get('name')}({c['function'].get('arguments')})"
             for c in r["message"].get("tool_calls") or [] if c.get("function")]
    text = "\n".join([(r["message"].get("content") or "").strip(), *calls]).strip()
    if r.get("end") == "length":
        return f"{text}\n(cut off: out of tokens{'' if text else ', still thinking'})".strip()
    return text or "(empty)"


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines())


def markdown(result: dict, ours: dict, theirs: dict, samples: list[dict]) -> str:
    a, b = result["ours"], result["candidate"]
    rows = [("checked questions right", *(f"{s['right']} of {s['asked']}" for s in (a, b))),
            ("your requests answered in form", *(f"{s['sound']} of {s['samples']}" for s in (a, b))),
            ("writing, tokens/s", *(s["write_tok_s"] or "-" for s in (a, b))),
            ("reading, tokens/s", *(s["read_tok_s"] or "-" for s in (a, b))),
            ("time for all of it, s", a["seconds"], b["seconds"]),
            ("load, s", *("was loaded" if s["load_s"] is None else s["load_s"] for s in (a, b))),
            ("GPU memory, GB", *(f"{s['vram'] / 1e9:.1f} on {s['device']}" for s in (a, b)))]
    out = [f"# {b['model']} tried against {a['model']}", "", time.strftime("%Y-%m-%d %H:%M"), "",
           f"| | {a['model']} | {b['model']} |", "|---|---|---|", *(f"| {t} | {x} | {y} |" for t, x, y in rows), "",
           "The checked questions are few: they show a model that is broken, not which of two good ones is better.",
           "", "## Checked questions", ""]
    for x, y in zip(ours["answers"], theirs["answers"]):
        out += [f"### {x['title']}", ""]
        for side, r in ((a, x), (b, y)):
            out += [f"**{side['model']}** ({'right' if r['ok'] else 'WRONG'}, {r['seconds']:.1f} s)", "",
                    _quote(_shown(r)), ""]
    if samples:
        out += ["## Your requests", ""]
    for i, (s, x, y) in enumerate(zip(samples, ours["samples"], theirs["samples"]), 1):
        last = s["body"]["messages"][-1] if s["body"]["messages"] else {}
        text = last.get("content") if isinstance(last.get("content"), str) else json.dumps(last.get("content"))
        out += [f"### {i}. asked of {s['model']}", "", _quote(text[-1500:]), ""]
        for side, r in ((a, x), (b, y)):
            out += [f"**{side['model']}** ({r['seconds']:.1f} s)", "", _quote(_shown(r)), ""]
    return "\n".join(out)
