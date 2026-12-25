"""Command line.

``serve`` runs the server. ``pull``, ``list``, ``rm`` work on the model store
directly. The rest talk to a running server's admin socket: ``ps``, ``load``,
``unload``, ``reload``, ``set``, ``pin``, ``unpin``, ``priority``,
``scheduler``, ``config``, and ``top`` (the terminal UI).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import urllib.request

from . import gguf, modules, speech
from .config import load_settings
from .names import ModelName
from .pull import PullError, pull
from .store import MT_LICENSE, MT_SYSTEM, MT_TEMPLATE, ModelNotFound, Store


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return str(n)


class _NoSignals:
    """Mixin: let the main server own SIGINT/SIGTERM."""

    def install_signal_handlers(self) -> None:  # uvicorn < 0.29
        pass

    def capture_signals(self):  # uvicorn >= 0.29
        import contextlib

        return contextlib.nullcontext()


def _claim_socket(path) -> None:
    """Remove a stale socket file; refuse if another server is listening."""
    import socket

    if not path.exists():
        return
    with socket.socket(socket.AF_UNIX) as s:
        try:
            s.connect(str(path))
        except OSError:
            path.unlink()
            return
    raise SystemExit(f"error: another sallama is running (admin socket {path})")


def _not_admin_poll(record: logging.LogRecord) -> bool:
    """False for an admin request that went well: `sallama top` makes one a
    second. (The admin server's ``access_log=False`` is not enough: uvicorn
    logs whenever the access logger has a handler, and it is shared.)"""
    args = record.args  # client, method, path, HTTP version, status
    if record.name != "uvicorn.access" or not isinstance(args, tuple) or len(args) != 5:
        return True
    return not (args[1] == "GET" and str(args[2]).startswith("/admin/") and int(args[4]) < 400)


def server_log(path) -> logging.Handler:
    """server.log, at most 5 files of 10 MB."""
    from logging.handlers import RotatingFileHandler

    handler = RotatingFileHandler(path, maxBytes=10 * 10**6, backupCount=4)
    handler.addFilter(_not_admin_poll)
    return handler


def cmd_serve(args, settings) -> int:
    import os

    import uvicorn

    from .admin import create_admin_app
    from .api import create_app
    from .manager import ModelManager

    if args.host:
        settings.host = settings.cli_overrides["host"] = args.host
    if args.port:
        settings.port = settings.cli_overrides["port"] = args.port
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # engine health polls
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    file_log = server_log(settings.logs_dir / "server.log")
    file_log.setFormatter(logging.Formatter(fmt))

    store = Store(settings.models_dir)
    manager = ModelManager(settings, store)
    sock = settings.admin_socket
    sock.parent.mkdir(parents=True, exist_ok=True)
    _claim_socket(sock)
    os.umask(0o077)  # socket, logs and engine logs: this user only

    quiet = type("Server", (_NoSignals, uvicorn.Server), {})
    main_server = quiet(uvicorn.Config(
        create_app(settings, store, manager), host=settings.host, port=settings.port, log_level="info"))
    admin_server = quiet(uvicorn.Config(
        create_admin_app(settings, store, manager), uds=str(sock), lifespan="off",
        log_config=None, access_log=False))  # leave the main server's logging alone
    for name in ("", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).addHandler(file_log)

    async def run() -> None:
        import signal

        loop = asyncio.get_running_loop()

        def stop() -> None:
            main_server.should_exit = True
            admin_server.should_exit = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)
        admin_task = asyncio.create_task(admin_server.serve())
        try:
            while not admin_server.started and not admin_task.done():
                await asyncio.sleep(0.05)
            if sock.exists():
                os.chmod(sock, 0o600)  # uvicorn makes it 666
            await main_server.serve()
        finally:
            admin_server.should_exit = True
            await admin_task
            sock.unlink(missing_ok=True)

    asyncio.run(run())
    return 0


def cmd_pull(args, settings) -> int:
    store = Store(settings.models_dir)

    async def run(model: str) -> None:
        if len(args.model) > 1:
            print(f"── {model}")
        open_line = None  # status of the progress line being redrawn
        async for event in pull(store, model, registry=settings.registry, speech_settings=settings.speech,
                                settings=settings):
            status = event["status"]
            if event.get("total"):
                pct = 100 * event.get("completed", 0) // event["total"]
                print(f"\r{status}: {pct:3d}% of {_size(event['total'])}", end="", flush=True)
                open_line = status
                continue
            if open_line:
                print()
                open_line = None
            print(status)
        if open_line:
            print()

    failed = 0
    for model in args.model:
        try:
            asyncio.run(run(model))
        except (PullError, ValueError, ModelNotFound, RuntimeError) as exc:
            print(f"\nerror: {exc}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def show_info(settings, store: Store, raw_name: str) -> dict:
    """What `show` prints: the model as stored and as it would be served."""
    from .manager import ModelManager

    model = store.get(raw_name)
    manager = ModelManager(settings, store, gpu_reader=lambda: [])
    kind = manager.kind(model)
    ms = manager.model_settings(model)
    spec = manager.spec(model)
    info: dict = {"name": model.name.display, "id": model.id, "kind": kind,
                  "modified": model.modified.astimezone().strftime("%Y-%m-%d %H:%M")}
    if speech.is_speech(model):
        cfg = speech.config(store, model)
        info.update({"backend": cfg.get("backend"), "loads": cfg.get("model"),
                     "files": "Hugging Face cache (" + (settings.speech.env.get("HF_HUB_CACHE") or "default") + ")",
                     "worker python": settings.speech.python, "vram estimate": _size(int(cfg.get("vram") or 0))})
    else:
        meta = manager.metadata(model)
        cfg = store.config(model)
        caps = ["embedding"] if kind == "embedding" else ["completion"]
        if kind != "embedding":
            template = str(meta.get("tokenizer.chat_template") or "")
            caps += [c for c, ok in (("tools", "tools" in template),
                                     ("thinking", "enable_thinking" in template or "reasoning_content" in template),
                                     ("vision", store.projector_path(model) is not None),
                                     ("draft", spec.draft is not None)) if ok]
        info.update({
            "architecture": meta.get("general.architecture", ""), "parameters": cfg.get("model_type", ""),
            "quantization": cfg.get("file_type", ""), "size": _size(model.size),
            "trained context": gguf.arch_value(meta, "context_length"),
            "served context": spec.ctx_per_slot, "slots": spec.parallel, "capabilities": ", ".join(caps),
            "weights": str(spec.weights),
        })
        if spec.projector:
            info["projector"] = str(spec.projector)
        if spec.draft:
            info["draft"] = str(spec.draft)
        params = store.params(model)
        if params:
            info["model parameters"] = ", ".join(f"{k}={v}" for k, v in params.items())
    ka = ms.keep_alive if ms.keep_alive is not None else settings.keep_alive
    keep = "never unloads" if ms.pin or ka < 0 else (f"{ka / 3600:g}h" if ka >= 3600 and not ka % 3600 else
                                                    f"{ka / 60:g}m" if ka >= 60 else f"{ka:g}s")
    info.update({"device": spec.device or "auto", "keep_alive": keep,
                 "priority": ms.priority or settings.default_priority, "pinned": bool(ms.pin)})
    if spec.extra_args and not speech.is_speech(model):
        info["extra args"] = " ".join(spec.extra_args)
    overrides = settings.models.get(model.name.display)
    if overrides:
        info["overrides"] = ", ".join(k for k, v in overrides.__dict__.items() if v not in (None, [], False))
    return info


def cmd_show(args, settings) -> int:
    store = Store(settings.models_dir)
    try:
        model = store.get(args.model)
    except (ModelNotFound, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    part = next((p for p in ("modelfile", "template", "system", "license", "parameters") if getattr(args, p)), None)
    if part:
        if part == "parameters":
            print(json.dumps(store.params(model), indent=1))
        elif part == "modelfile":
            text = f"FROM {store.weights_path(model)}\n" if not speech.is_speech(model) else ""
            mt = {"template": MT_TEMPLATE, "system": MT_SYSTEM}
            for key, media in mt.items():
                body = store.text_layer(model, media)
                if body:
                    text += f'{key.upper()} """{body}"""\n'
            for k, v in store.params(model).items():
                for x in v if isinstance(v, list) else [v]:
                    text += f"PARAMETER {k} {json.dumps(x) if isinstance(x, str) else x}\n"
            print(text, end="")
        else:
            media = {"template": MT_TEMPLATE, "system": MT_SYSTEM, "license": MT_LICENSE}[part]
            print(store.text_layer(model, media))
        return 0
    info = show_info(settings, store, args.model)
    if args.json:
        print(json.dumps(info, indent=1))
        return 0
    width = max(len(k) for k in info)
    for key, value in info.items():
        print(f"  {key:<{width}}  {value}")
    return 0


def cmd_list(args, settings) -> int:
    store = Store(settings.models_dir)
    rows = [
        (m.name.display, m.id, "speech" if speech.is_speech(m) else _size(m.size), m.modified.astimezone().strftime("%Y-%m-%d %H:%M"))
        for m in store.list()
    ]
    widths = [max(len(r[i]) for r in rows + [("NAME", "ID", "SIZE", "MODIFIED")]) for i in range(4)]
    for row in [("NAME", "ID", "SIZE", "MODIFIED"), *rows]:
        print("  ".join(col.ljust(w) for col, w in zip(row, widths)))
    return 0


def cmd_rm(args, settings) -> int:
    store = Store(settings.models_dir)
    try:
        store.delete(ModelName.parse(args.model))
    except ModelNotFound as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"deleted '{args.model}'")
    return 0


def cmd_ps(args, settings) -> int:
    url = f"http://{settings.host}:{settings.port}/api/ps"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            models = json.load(resp)["models"]
    except OSError as exc:
        print(f"error: server not reachable at {url}: {exc}", file=sys.stderr)
        return 1
    print(f"{'NAME':32} {'VRAM':>9} {'IN RAM':>9} {'CONTEXT':>8}  UNTIL")
    for m in models:
        ctx = m["context_length"] or "-"  # speech models have no context window
        print(f"{m['name']:32} {_size(m['size_vram']):>9} "
              f"{_size(m['size_ram']) if m.get('size_ram') else '-':>9} {ctx:>8}  {m['expires_at'] or 'forever'}")
    return 0


class AdminClient:
    """Talks to the admin API over its Unix socket."""

    def __init__(self, settings):
        import httpx

        self.socket = settings.admin_socket
        self.http = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(self.socket)), base_url="http://sallama", timeout=600
        )

    def call(self, method: str, path: str, **kwargs):
        import httpx

        try:
            resp = self.http.request(method, path, **kwargs)
        except httpx.TransportError:
            raise SystemExit(f"error: no server on {self.socket} (is `sallama serve` running?)") from None
        data = resp.json()
        if resp.status_code >= 400:
            raise SystemExit(f"error: {data.get('error', data)}")
        return data


def _duration(seconds) -> str:
    if seconds is None:
        return "-"
    if seconds < 0:
        return "forever"
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def cmd_load(args, settings) -> int:
    r = AdminClient(settings).call("POST", "/admin/load", json={"model": args.model})
    print(f"loaded {r['model']} in {r['load_seconds']}s")
    return 0


def cmd_unload(args, settings) -> int:
    r = AdminClient(settings).call("POST", "/admin/unload", json={"model": args.model})
    print(f"unloaded {r['model']}" if r["unloaded"] else f"{r['model']} was not loaded")
    return 0


def cmd_reload(args, settings) -> int:
    r = AdminClient(settings).call("POST", "/admin/reload", json={"model": args.model})
    print(f"reloaded {r['model']}" if r["reloaded"] else f"{r['model']} is not loaded; new settings apply on load")
    return 0


def cmd_set(args, settings) -> int:
    if not args.value or args.value == ["default"]:
        value = None
    elif args.key == "extra_args":
        value = args.value
    else:
        value = args.value[0]
    r = AdminClient(settings).call("POST", "/admin/set", json={"model": args.model, "key": args.key, "value": value})
    shown = "default" if r["value"] is None else r["value"]
    print(f"{r['model']}: {r['key']} = {shown}")
    if r["applies"] == "now":
        print("applied now")
    elif r["pending_restart"]:
        print(f"applies on next load; run `sallama reload {r['model']}` to apply now")
    else:
        print("applies when the model next loads")
    if r["server_restart_needed"]:
        print(f"note: the config file also changes {', '.join(r['server_restart_needed'])}, "
              "which needs a server restart")
    return 0


def cmd_pin(args, settings) -> int:
    value = "on" if args.command == "pin" else None
    r = AdminClient(settings).call("POST", "/admin/set", json={"model": args.model, "key": "pin", "value": value})
    if r["value"]:
        print(f"pinned {r['model']}: loads now if needed, never unloaded or evicted")
    else:
        print(f"unpinned {r['model']}: unloads after its keep_alive")
    return 0


def cmd_priority(args, settings) -> int:
    client = AdminClient(settings)
    if args.action == "add":
        rule = {k: v for k, v in (("client", args.client), ("addr", args.addr), ("user_agent", args.user_agent),
                                  ("model", args.model)) if v}
        rule["priority"] = args.value
        r = client.call("POST", "/admin/priority", json={"action": "add", "rule": rule})
        print(f"added rule {len(r['rules'])}: {_rule_text(r['rule'])}")
        return 0
    if args.action == "rm":
        r = client.call("POST", "/admin/priority", json={"action": "remove", "index": args.value})
        print(f"removed: {_rule_text(r['rule'])}")
        return 0
    if args.action == "set":
        if not args.model or not args.value:
            raise SystemExit("usage: sallama priority set --model MODEL CLASS|default")
        value = None if args.value == "default" else args.value
        r = client.call("POST", "/admin/set", json={"model": args.model, "key": "priority", "value": value})
        print(f"{r['model']}: priority = {r['value'] or 'default'} (applies now)")
        return 0
    r = client.call("GET", "/admin/scheduler")
    print(f"classes, highest first: {', '.join(r['classes'])}")
    print("order: header X-Sallama-Priority, then client rules, then model rules / model priority, "
          f"then default ({r['default_priority']})")
    print("rules:" if r["rules"] else "rules: none (sallama priority add --client NAME CLASS)")
    for rule in r["rules"]:
        print(f"  {rule['index']}. {_rule_text(rule)}")
    for name, p in (r.get("model_priorities") or {}).items():
        print(f"  model {name}: {p}")
    if r["pins"]:
        print(f"pinned: {', '.join(r['pins'])}")
    return 0


def _rule_text(rule: dict) -> str:
    match = " ".join(f"{k}={rule[k]}" for k in ("client", "addr", "user_agent", "model") if rule.get(k))
    return f"{match} -> {rule.get('priority')}"


def cmd_scheduler(args, settings) -> int:
    client = AdminClient(settings)
    if args.key:
        if args.value is None:
            raise SystemExit("usage: sallama scheduler KEY VALUE ('default' resets it)")
        r = client.call("POST", "/admin/scheduler/set", json={"key": args.key, "value": args.value})
        print(f"{r['key']} = {'default' if r['value'] is None else r['value']} (applies now)")
        return 0
    k = client.call("GET", "/admin/scheduler")["knobs"]
    for key, value in k.items():
        if key in ("min_residency", "cooldown", "load_wait", "substitute_after", "breaker_window",
                   "breaker_cooldown", "offload_protect"):
            value = _duration(value)
        elif isinstance(value, bool):
            value = "on" if value else "off"
        elif isinstance(value, float):
            value = f"{value:g}"
        print(f"{key:22} {value}")
    st = client.call("GET", "/admin/state")
    for w in st.get("warm") or []:
        parked = w.get("parked")
        cached = "" if w.get("residency") is None else f", weights {100 * w['residency']:.0f}% cached"
        what = f"{parked['tokens']} tokens parked" if parked else "nothing parked"
        print(f"warm: {w['name']} ({what}{cached}, {_duration(w['cooldown_left'])} left)")
    return 0


_REASON_COLUMNS = (("oom_failed", "FAILED"), ("load_wait_timeout", "TIMEOUT"), ("oom_retry", "OOM"),
                   ("no_room", "NOROOM"), ("thrash", "THRASH"), ("partial_offload", "OFFLOAD"),
                   ("work_oom", "WORKOOM"), ("substituted", "SUBST"), ("cpu_fallback", "CPU"),
                   ("refused", "REFUSED"), ("offloaded", "TO RAM"), ("ctx_grown", "GREW"),
                   ("ctx_refused", "TOOLONG"))


def _gb(n) -> str:
    return f"{(n or 0) / 1e9:.1f}"


def cmd_congestion(args, settings) -> int:
    """Memory congestion (M6): what ran out of room, why, and what to change."""
    client = AdminClient(settings)
    if args.action == "reset":
        r = client.call("POST", "/admin/congestion/reset", json={"model": args.model} if args.model else {})
        print(f"closed: {', '.join(r['closed'])}" if r["closed"] else "no open breaker")
        return 0
    if args.action == "apply":
        if not args.model:
            raise SystemExit("usage: sallama congestion apply MODEL")
        r = client.call("POST", "/admin/congestion/apply", json={"model": args.model})
        gone = f"; unloaded {', '.join(r['unloaded'])}" if r["unloaded"] else ""
        print(f"{r['model']}: device cpu, pinned (saved to the config){gone}")
        return 0
    from .config import parse_keep_alive

    since = parse_keep_alive(args.since, 86400) if args.since else 86400
    params = {"since": since, "recent": args.events} | ({"model": args.model} if args.model else {})
    r = client.call("GET", "/admin/congestion", params=params)
    print(f"memory congestion, last {_duration(since)}")
    margins = ", ".join(f"GPU{g} {_gb(b)} GB" for g, b in sorted(r.get("safety", {}).items()))
    reserved = ", ".join(f"GPU{g} {_gb(b)} GB" for g, b in sorted(r.get("reserved", {}).items())) or "none"
    print(f"safety margin: {margins or '-'}   speech work reserved: {reserved}")
    for b in r.get("breakers") or []:
        state = b["state"].replace("_", "-")
        left = f", {_duration(b['retry_after'])} left" if b["state"] == "open" else ""
        print(f"breaker {state}: {b['model']} (trip {b['trips']}{left}) {b['reason']}")
    if not r["models"]:
        print("no congestion recorded")
    else:
        cols = [(k, h) for k, h in _REASON_COLUMNS if any(m["counts"].get(k) for m in r["models"])]
        width = max(len(m["model"]) for m in r["models"]) + 2
        print("MODEL".ljust(width) + "".join(h.rjust(9) for _, h in cols) + "  EST.ERR  CLIENTS")
        for m in r["models"]:
            err = max(m.get("estimate_error", {}).values(), default=0)
            clients = ", ".join(f"{c} {n}" for c, n in list(m["clients"].items())[:3]) or "-"
            print(m["model"].ljust(width) + "".join(str(m["counts"].get(k, 0)).rjust(9) for k, _ in cols)
                  + f"  {_gb(err):>6}  {clients}")
    recs = r.get("recommendations") or []
    if recs:
        print("recommendations:")
        for rec in recs:
            hint = f"  (sallama congestion apply {rec['model']})" if rec.get("kind") == "demote" else ""
            print(f"  - {rec['text']}{hint}")
    if args.events and r.get("recent"):
        print("recent:")
        for e in r["recent"][-args.events:]:
            when = time.strftime("%H:%M:%S", time.localtime(e["at"]))
            who = f" [{e['client']}]" if e.get("client") else ""
            extra = f" -> {e['partner']}" if e.get("partner") else ""
            print(f"  {when} {e['reason']:<18} {e['model']}{extra}{who} {e.get('detail', '')}".rstrip())
    return 0


_CAUSE_TEXT = {"reload": "the model had been unloaded", "slot_taken": "another conversation took its slot",
               "other_conversation": "read in another conversation", "engine": "in its slot, but not reused"}


def cmd_history(args, settings) -> int:
    """The request log (M8): where the time went, and what was read twice."""
    from .config import parse_keep_alive

    since = parse_keep_alive(args.since, 86400) if args.since else 86400
    params = {"since": since} | ({"model": args.model} if args.model else {})
    r = AdminClient(settings).call("GET", "/admin/history", params=params)
    if args.json:
        print(json.dumps(r, indent=1))
        return 0
    state = f"kept {r['keep_days']} days" if r["on"] else "off"
    print(f"request log ({state}), last {_duration(since)}")
    if r.get("dropped"):
        print(f"{r['dropped']} rows could not be written")
    if not r["models"]:
        print("nothing recorded")
        return 0
    width = max(len(m["model"]) for m in r["models"]) + 2
    print("MODEL".ljust(width) + "REQUESTS  FAILED  WAITED  WAIT S  LOADS  READ TOK  READ S   AGAIN  WRITTEN  WRITE S")
    for m in r["models"]:
        again = sum(c["tokens"] for c in m["again"].values())
        share = f"{100 * again / m['read_tokens']:.0f}%" if m["read_tokens"] else "-"
        print(f"{m['model']:<{width}}{m['requests']:>8}{m['failed']:>8}{m['waited']:>8}{m['wait_s']:>8.0f}"
              f"{m['loads']:>7}{m['read_tokens']:>10}{m['prompt_s']:>8.0f}{share:>8}{m['gen_tokens']:>9}"
              f"{m['gen_s']:>9.0f}")
    for m in r["models"]:
        for cause, c in sorted(m["again"].items(), key=lambda kv: -kv[1]["tokens"]):
            print(f"  {m['model']}: {c['tokens']} tokens read again in {c['requests']} requests: "
                  f"{_CAUSE_TEXT.get(cause, cause)}")
        if len(m["speed"]) > 1:
            print(f"  {m['model']}: tok/s per request by slots busy: "
                  + ", ".join(f"{n}: {v:.0f}" for n, v in sorted(m["speed"].items(), key=lambda kv: int(kv[0]))))
        if m["parks"]:
            skipped = {k: m["parks"].pop(k, 0) for k in ("skipped", "missed")}
            print(f"  {m['model']}: parked {sum(m['parks'].values())} caches in {m['park_s']:.0f} s"
                  + "".join(f", {n} {k}" for k, n in sorted(m["parks"].items(), key=lambda kv: -kv[1]))
                  + (f"; {sum(skipped.values())} not worth parking, {skipped['missed']} of them needed after all"
                     if any(skipped.values()) else ""))
    _print_learned(r, args.model)
    return 0


def _knob_text(knob: str, value: float) -> str:
    return f"{knob} {_duration(value)}"


def _print_tuner(r: dict) -> None:
    """The nightly tuner's last report."""
    if not r.get("at"):
        return
    when = time.strftime("%m-%d %H:%M", time.localtime(r["at"]))
    if r.get("error"):
        print(f"tuner ({when}): failed: {r['error']}")
        return
    base = f"tuner ({when}, {r['requests']} requests over {r['days']:g} days): "
    if r.get("change"):
        change = ", ".join(f"{_knob_text(k, r['before'][k])} -> {_duration(v)}" for k, v in r["change"].items())
        print(base + f"{change} saves about {r['gain_s']:.0f} s of waiting a day"
              + (" (applied, on trial)" if r.get("applied") else ""))
        if not r.get("applied"):
            for k, v in r["change"].items():
                print(f"  sallama scheduler {k} {_duration(v)}" if k != "keep_alive" else
                      f"  keep_alive: {_duration(v)} in the config file")
    elif r.get("verdict"):
        print(base + f"the last change is {r['verdict']['outcome']}")
    else:
        print(base + (r.get("why_not") or "nothing to change"))
    lost = {k: v for k, v in (r.get("lost") or {}).items() if k != "held" and abs(v) >= 1}
    if lost:
        words = {"load": "loading", "read": "reading lost prompts again", "write": "writing with layers in RAM",
                 "wait": "waiting for other models"}
        print("  lost a day, simulated: " + ", ".join(f"{v:.0f} s {words.get(k, k)}" for k, v in
                                                    sorted(lost.items(), key=lambda kv: -kv[1])))


def cmd_tune(args, settings) -> int:
    """Run the nightly tuner now (M8)."""
    r = AdminClient(settings).call("POST", "/admin/tune")
    print(json.dumps(r, indent=1)) if args.json else _print_tuner(r)
    return 0


_LEVELS = {"update": "newer build", "better": "BETTER", "look": "worth a look"}


def _print_watch(r: dict) -> None:
    if not r["enabled"]:
        print("the daily check for better models is off (sallama watch on)")
        return
    when = f"checked {_duration(time.time() - r['at'])} ago" if r["at"] else "not checked yet"
    soon = "now" if r["running"] else f"in {_duration(max(0, r['next_at'] - time.time()))}"
    print(f"{when}, next {soon}")
    for name, s in r["sources"].items():
        if s["error"]:
            age = f"using the copy of {_duration(s['age'])} ago" if s["age"] is not None else "no copy yet"
            print(f"  {name}: failed ({s['error']}); {age}")
    if r["at"] and not r["findings"]:
        print("nothing better found for the models you use")
    for i, x in enumerate(r["findings"], 1):
        what = x["model"] if x["level"] == "update" else f"{x['candidate']} for {x['model']}"
        size = f", {_size(x['size'])}, {x['fit']}" if x["size"] and x["fit"] else ""
        print(f"{i}. {_LEVELS[x['level']]}: {what}{size}{'  (new)' if x.get('new') else ''}")
        for line in x["why"]:
            print(f"     {line}")
        for line in x["notes"]:
            print(f"     note: {line}")
        if x["pull"]:
            print(f"     sallama pull {x['pull']}")
    if r["held_back"]:
        print("scored higher, but not for this machine:")
        for x in r["held_back"]:
            print(f"  - {x['candidate']} for {x['model']}: {x['reason']}")
    for t in r["trials"][-3:]:
        print(f"tried {time.strftime('%m-%d %H:%M', time.localtime(t['at']))}: {_trial_line(t)}\n  {t['file']}")
    if r["dismissed"]:
        print(f"{r['dismissed']} dismissed (sallama watch restore shows them again)")
    if r["samples"]:
        print(f"keeping your last {r['samples']} chat requests for trials ({r.get('samples_kept', 0)} so far)")


def _trial_line(t: dict) -> str:
    a, b = t["ours"], t["candidate"]

    def side(s: dict) -> str:
        return (f"{s['model']} {s['right']}/{s['asked']} right, {s['write_tok_s'] or '-'} tok/s, "
                f"{s['vram'] / 1e9:.1f} GB")

    return f"{side(b)}; {side(a)}"


def cmd_watch(args, settings) -> int:
    """Better models than ours (M9)."""
    client = AdminClient(settings)
    if args.action in ("show", "run"):
        if args.action == "run" and not args.json:
            print("asking the public lists, about half a minute…", file=sys.stderr)
        r = client.call("GET", "/admin/watch") if args.action == "show" else client.call("POST", "/admin/watch/run")
        print(json.dumps(r, indent=1)) if args.json else _print_watch(r)
    elif args.action in ("on", "off"):
        client.call("POST", "/admin/watch/set", json={"key": "enabled", "value": args.action})
        print(f"daily check for better models: {args.action}")
    elif args.action == "samples":
        if args.what is None:
            raise SystemExit("usage: sallama watch samples N   (0 stops, and deletes those kept)")
        r = client.call("POST", "/admin/watch/set", json={"key": "samples", "value": args.what})
        print(f"keeping the last {r['value']} chat requests, text included, on this machine" if r["value"]
              else f"no requests are kept; {r['deleted']} deleted")
    elif args.action == "restore":
        print(f"{client.call('POST', '/admin/watch/dismiss', json={'restore': True})['restored']} shown again")
    elif args.what is None:
        raise SystemExit(f"usage: sallama watch {args.action} NUMBER|MODEL")
    elif args.action == "dismiss":
        r = client.call("POST", "/admin/watch/dismiss", json={"what": args.what})
        print(f"dismissed until a newer version: {', '.join(r['dismissed'])}")
    else:
        return _watch_trial(client, args)
    return 0


def _watch_trial(client: AdminClient, args) -> int:
    payload = {"model": args.what, "against": args.against}
    bar = False
    with client.http.stream("POST", "/admin/watch/trial", json=payload, timeout=None) as resp:
        if resp.status_code >= 400:
            resp.read()
            raise SystemExit(f"error: {resp.json().get('error')}")
        for line in resp.iter_lines():
            event = json.loads(line)
            if event.get("total"):
                pct = 100 * event.get("completed", 0) // event["total"]
                print(f"\r{event['status']}: {pct:3d}% of {_size(event['total'])}", end="", flush=True)
                bar = True
                continue
            if bar:
                print()
                bar = False
            if "error" in event:
                raise SystemExit(f"error: {event['error']}")
            if "result" not in event:
                print(event.get("status", ""))
                continue
            t = event["result"]
            for s in (t["ours"], t["candidate"]):
                load = "was loaded" if s["load_s"] is None else f"loaded in {s['load_s']} s"
                print(f"{s['model']}: {s['right']} of {s['asked']} checked questions right"
                      + (f" (wrong: {', '.join(s['wrong'])})" if s["wrong"] else "")
                      + (f", {s['sound']} of {s['samples']} of your requests answered in form" if s["samples"] else "")
                      + f"; writes {s['write_tok_s'] or '-'} and reads {s['read_tok_s'] or '-'} tok/s; "
                        f"{s['vram'] / 1e9:.1f} GB on {s['device']}, {load}")
            print(f"answers side by side: {t['file']}")
    return 0


def _print_learned(r: dict, model: str | None) -> None:
    learned = {n: v for n, v in sorted((r.get("learned") or {}).items())
               if not model or n == model or n.startswith(model + "@")}
    for c in r.get("changes") or []:
        if not model or c["model"] == model:
            result = {"kept": "kept", "undone": "undone"}.get(c["outcome"], "on trial")
            measured = f", measured {c['measured']:.0f} tok/s" if c["measured"] else ""
            print(f"{time.strftime('%m-%d %H:%M', time.localtime(c['at']))} {c['model']}: {c['before']} -> {c['slots']} "
                  f"slots, {result}{measured}: {c['reason']}")
    for c in (r.get("knob_changes") or []) if not model else []:
        measured = f", {c['measured']:+.0f} s a day since" if c["measured"] is not None else ""
        print(f"{time.strftime('%m-%d %H:%M', time.localtime(c['at']))} {_knob_text(c['knob'], c['before'])} -> "
              f"{_duration(c['after'])}, {c['outcome'] or 'on trial'}{measured}: about {c['expected']:.0f} s a day expected")
    if not model:
        _print_tuner(r.get("tuner") or {})
    for a in r.get("advice") or []:
        if not model or a["model"] == model:
            print(f"advice: {a['advised']} slots for {a['model']}, not {a['slots']}: {a['reason']} "
                  f"(sallama set {a['model']} parallel {a['advised']}, or self_tune apply)")
    if not learned:
        return
    print(f"learned (self_tune: {r['self_tune']}):")
    for name, v in learned.items():
        for layout, s in v.get("layouts", {}).items():
            speeds = [f"{verb} {s[k]:.0f} tok/s" for verb, k in (("reads", "read_tok_s"), ("writes", "write_tok_s"))
                      if k in s]
            if len(s.get("write_in_all") or {}) > 1:
                speeds.append("in all " + ", ".join(f"{v:.0f} with {n} busy" for n, v in s["write_in_all"].items()))
            print(f"  {name} on {layout}: " + ", ".join(speeds))
        p = v.get("parking")
        if p:
            text = f"  {name}: {100 * p['return_rate']:.0f}% of the caches that leave their slot are needed again"
            if p["decided"]:
                text += f"; {p['not_worth']} of {p['decided']} not worth parking, {p['gain_s']:+.0f} s against the fixed rule"
            print(text + (" (behind it lately: not followed)" if p["behind"] else ""))


def cmd_config(args, settings) -> int:
    client = AdminClient(settings)
    if args.action == "reload":
        r = client.call("POST", "/admin/config/reload")
        print(f"reloaded {r['path']}")
        for name in r["pending_restart"]:
            print(f"  {name}: settings changed, applies on reload (`sallama reload {name}`)")
        if r["server_restart_needed"]:
            print(f"  needs a server restart: {', '.join(r['server_restart_needed'])}")
        return 0
    r = client.call("GET", "/admin/config")
    print(f"# {r['path']}" + ("" if r["exists"] else " (not created yet: defaults only)"))
    print(r["text"], end="")
    models = client.call("GET", "/admin/models")["models"]
    print("\n# effective settings")
    for m in models:
        st = m.get("settings") or {}
        mark = " *" if m.get("overrides") else ""
        print(f"#  {m['name']:44} {m['kind']:10} {st.get('device') or '-':12} ctx {st.get('ctx_size')!s:>6} "
              f"slots {st.get('parallel')!s:>2} keep {_duration(st.get('keep_alive')):>8}{mark}")
    return 0


def cmd_engine(args, settings) -> int:
    from pathlib import Path

    from . import engines

    if args.action == "install":
        source = Path(args.source)
        print(f"copying llama-server from {source} into {settings.home / 'engine'} …")
        try:
            target = engines.install(settings.home, source, args.name)
        except (OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"installed {target.name} ({(target / 'VERSION').read_text().splitlines()[0]}), now current")
        print("restart the server to use it")
        return 0
    if args.action == "use":
        if not args.name:
            print("error: engine use NAME", file=sys.stderr)
            return 1
        try:
            engines.use(settings.home, args.name)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"current engine: {args.name}; restart the server to use it")
        return 0
    rows = engines.installed(settings.home)
    print(f"in use by new loads: {settings.engine.llama_server}")
    for r in rows:
        print(f"{'*' if r['current'] else ' '} {r['name']:24} {r['version']}")
    if not rows:
        print("no pinned copy yet: `sallama engine install`")
    return 0


def cmd_module(args, settings) -> int:
    if args.action != "list" and not args.name:
        print(f"error: module {args.action} NAME (known: {', '.join(modules.CATALOG)})", file=sys.stderr)
        return 1
    store = Store(settings.models_dir)
    try:
        if args.action == "install":
            version = modules.install(settings.home, args.name, settings.modules.accept_licenses)
            names = [n for n, m in modules.MODELS.items() if m["module"] == args.name]
            print(f"installed {args.name} {version}; next: sallama pull {' '.join(names)}")
            return 0
        if args.action == "remove":
            modules.remove(settings.home, store, args.name)
            print(f"removed {args.name}")
            return 0
    except (RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for name, entry in modules.CATALOG.items():
        have = modules.installed_version(settings.home, name)
        state = "not installed" if have is None else have if have == entry["version"] else \
            f"{have} ({entry['version']} available: sallama module install {name})"
        print(f"{name:12} {state:16} {entry['about']}")
        print(f"{'':12} licence: {entry['license']}"
              + (" [accepted]" if modules.license_accepted(name, settings.modules.accept_licenses) else
                 f" [not accepted: modules.accept_licenses in {settings_path(args)}]"))
        for model, m in modules.MODELS.items():
            if m["module"] == name:
                print(f"{'':12} model {model}: {m['about']}, {_size(sum(f['size'] for f in m['files']))}")
    return 0


def settings_path(args) -> str:
    return str(args.config or "the config file")


def cmd_import(args, settings) -> int:
    import os
    import pwd
    from pathlib import Path

    from .config import load_settings
    from .importer import import_models

    owner = None
    if os.geteuid() == 0 and os.environ.get("SUDO_UID"):
        # Under sudo: import into the invoking user's store, owned by them.
        uid, gid = int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", os.environ["SUDO_UID"]))
        user_home = Path(pwd.getpwuid(uid).pw_dir)
        os.environ["HOME"] = str(user_home)
        for var in ("XDG_DATA_HOME", "XDG_CONFIG_HOME"):
            os.environ.pop(var, None)
        settings = load_settings(args.config or (
            user_home / ".config/sallm-server/config.yaml"
            if not (user_home / ".config/sallama").exists() and (user_home / ".config/sallm-server").exists()
            else user_home / ".config/sallama/config.yaml"))
        owner = (uid, gid)
    source = Path(args.source)
    if not os.access(source / "manifests", os.R_OK | os.X_OK):
        print(f"error: cannot read {source} (it belongs to the ollama user); run with sudo:\n"
              f"  sudo {sys.argv[0]} import-ollama", file=sys.stderr)
        return 1
    store = Store(settings.models_dir)
    print(f"{'(dry run) ' if args.dry_run else ''}importing from {source} into {store.root}")
    total, count = 0, 0
    for name, what, size in import_models(source, store, args.models or None, owner=owner,
                                          dry_run=args.dry_run, force=args.force):
        print(f"  {name:48} {what}{f'  {_size(size)}' if size else ''}")
        if size:
            total += size
            count += 1
    print(f"{count} models, {_size(total)}" + (" (shared blocks on btrfs: no extra disk)" if total and not args.dry_run else ""))
    return 0


def cmd_top(args, settings) -> int:
    try:
        from .tui import run
    except ImportError as exc:
        print(f"error: the terminal UI needs the [ui] extra (textual): {exc}", file=sys.stderr)
        return 1
    return run(settings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sallama")
    parser.add_argument("--config", help="YAML settings file")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve", help="run the API server")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p = sub.add_parser("pull", help="download models (Ollama registry, hf.co GGUF, speech catalog)",
                       description="Names: gemma4:26b (Ollama registry), hf.co/org/repo:quant (GGUF on "
                                   "Hugging Face), or a speech model: " + ", ".join(speech.CATALOG) + "; or a module's model: " + ", ".join(modules.MODELS) + ".")
    p.add_argument("model", nargs="+")
    p = sub.add_parser("show", help="show a model: kind, context, capabilities, settings")
    p.add_argument("model")
    for part in ("modelfile", "template", "system", "license", "parameters"):
        p.add_argument(f"--{part}", action="store_true", help=f"print only the {part}")
    p.add_argument("--json", action="store_true")
    sub.add_parser("list", help="list downloaded models")
    p = sub.add_parser("rm", help="delete a model")
    p.add_argument("model")
    sub.add_parser("ps", help="list loaded models")
    for name, text in (("load", "load a model now"), ("unload", "unload a model now"),
                       ("reload", "restart a loaded model with its current settings")):
        sub.add_parser(name, help=text).add_argument("model")
    p = sub.add_parser("set", help="change a model setting (saved to the config file)",
                       description="Keys: device (CUDA0, CUDA1, CUDA0,CUDA1, cpu), ctx_size (e.g. 16384 or 16k), "
                                   "parallel, keep_alive (e.g. 30m, -1 = never unload), draft (on/off: "
                                   "speculative decoding with the model's draft layer), extra_args "
                                   "(put -- before values starting with -). When it cannot be loaded: "
                                   "substitutes (auto, a list of models, or off), cpu_fallback (on/off), "
                                   "on_congestion (e.g. substitute,cpu,refuse). "
                                   "Memory: offload (auto, off, or how many layers of a mixture-of-experts "
                                   "model keep their experts in RAM), ctx_max (how far its context may grow). "
                                   "Value 'default' (or none) removes the override.")
    p.add_argument("model")
    p.add_argument("key", choices=["device", "ctx_size", "parallel", "keep_alive", "draft", "pin", "priority",
                                   "extra_args", "substitutes", "cpu_fallback", "on_congestion", "offload", "ctx_max"])
    p.add_argument("value", nargs="*")
    for name, text in (("pin", "keep a model always loaded (loads it now)"),
                       ("unpin", "let a pinned model unload again")):
        sub.add_parser(name, help=text).add_argument("model")
    p = sub.add_parser("priority", help="show or change request priority classes and rules",
                       description="Classes, highest first: speech, interactive, helper, batch. "
                                   "Examples: `priority add --client pawn-memory batch`, "
                                   "`priority add --user-agent 'litellm*' interactive`, `priority rm 2`, "
                                   "`priority set --model qwen3-embedding:0.6b batch`.")
    p.add_argument("action", nargs="?", choices=["show", "add", "rm", "set"], default="show")
    p.add_argument("value", nargs="?", help="add/set: the class; rm: the rule number")
    p.add_argument("--client", help="glob on the X-Sallama-Client header")
    p.add_argument("--addr", help="glob on the source address")
    p.add_argument("--user-agent", dest="user_agent", help="glob on the User-Agent header")
    p.add_argument("--model", help="glob on the model name (set: the model)")
    p = sub.add_parser("scheduler", help="show or change scheduler settings",
                       description="Keys: min_residency, cooldown, load_wait (durations, e.g. 2m), parking, "
                                   "move_to_fit, affinity (on/off), park_ram_gb, page_cache_gb, ram_reserve_gb, "
                                   "park_min_tokens, default_priority. Memory congestion: on_congestion "
                                   "(substitute,cpu,refuse), substitute_after, breaker_threshold, breaker_window, "
                                   "breaker_cooldown, substitute_report (header/model), safety_adaptive, "
                                   "safety_max_gb, cpu_kinds, cpu_max_gb, auto_demote (off/suggest/apply), "
                                   "auto_demote_threshold, congestion_log_days, request_log_days, self_tune "
                                   "(off/suggest/apply), slots_max. Memory layout: offload "
                                   "(auto/off: experts in RAM rather than unload a model in use), "
                                   "offload_max_ram_gb, offload_protect, ctx_max (e.g. 128k). Value 'default' resets one.")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    p = sub.add_parser("congestion", help="memory congestion: what ran out of room, why, what to change",
                       description="show (default): counts per model, circuit breakers, safety margins and "
                                   "recommendations; reset [MODEL]: close circuit breakers; apply MODEL: move "
                                   "it to the CPU as recommended (device cpu, pin).")
    p.add_argument("action", nargs="?", choices=["show", "reset", "apply"], default="show")
    p.add_argument("model", nargs="?")
    p.add_argument("--since", default="24h", help="window, e.g. 1h, 30m (default 24h)")
    p.add_argument("--events", type=int, default=10, help="recent events to list (0: none)")
    p = sub.add_parser("history", help="request log: where the time went, what was read twice and why")
    p.add_argument("model", nargs="?")
    p.add_argument("--since", default="24h", help="window, e.g. 1h, 720h (default 24h)")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("tune", help="replay the request log now and look for better scheduler settings")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("watch", help="better models than the ones you use, checked daily")
    p.add_argument("action", nargs="?", default="show",
                   choices=["show", "run", "dismiss", "restore", "on", "off", "trial", "samples"],
                   help="run: check now; dismiss: hide one until its next version; restore: show dismissed ones; "
                        "trial: pull one and ask it and ours the same questions; "
                        "samples N: keep the last N chat requests, text included, for trials (default 0)")
    p.add_argument("what", nargs="?", help="number as listed, or model name")
    p.add_argument("--against", help="trial: which of your models to compare it with")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("config", help="show the config, or reload it after a hand edit")
    p.add_argument("action", nargs="?", choices=["show", "reload"], default="show")
    sub.add_parser("top", help="terminal UI: monitor and manage")
    p = sub.add_parser("import-ollama", help="import models from Ollama's store (run with sudo)")
    p.add_argument("models", nargs="*", help="only these (default: all)")
    p.add_argument("--from", dest="source", default="/usr/share/ollama/.ollama/models")
    p.add_argument("--dry-run", action="store_true", help="list what would be imported")
    p.add_argument("--force", action="store_true", help="re-import models already in the store")
    p = sub.add_parser("engine", help="pinned copy of llama-server: install, list, use")
    p.add_argument("action", nargs="?", choices=["list", "install", "use"], default="list")
    p.add_argument("name", nargs="?", help="engine name (install: default ollama-<version>)")
    p.add_argument("--from", dest="source", default="/usr/local/lib/ollama", help="where to copy from")
    p = sub.add_parser("module", help="other engines, for models llama-server cannot run: list, install, remove",
                       description="Each module has its own environment under <home>/modules. Its licence must be "
                                   "in modules.accept_licenses in the config.")
    p.add_argument("action", nargs="?", choices=["list", "install", "remove"], default="list")
    p.add_argument("name", nargs="?", help="module: " + ", ".join(modules.CATALOG))
    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    handler = {
        "serve": cmd_serve, "pull": cmd_pull, "show": cmd_show, "list": cmd_list, "rm": cmd_rm, "ps": cmd_ps,
        "load": cmd_load, "unload": cmd_unload, "reload": cmd_reload, "set": cmd_set,
        "pin": cmd_pin, "unpin": cmd_pin, "priority": cmd_priority, "scheduler": cmd_scheduler,
        "congestion": cmd_congestion, "history": cmd_history, "tune": cmd_tune, "watch": cmd_watch,
        "config": cmd_config, "top": cmd_top, "engine": cmd_engine, "module": cmd_module, "import-ollama": cmd_import,
    }
    return handler[args.command](args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
