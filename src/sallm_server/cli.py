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
import urllib.request

from .config import load_settings
from .names import ModelName
from .pull import PullError, pull
from .store import ModelNotFound, Store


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
    raise SystemExit(f"error: another sallm-server is running (admin socket {path})")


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
    file_log = logging.FileHandler(settings.logs_dir / "server.log")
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

    async def run() -> None:
        open_line = None  # status of the progress line being redrawn
        async for event in pull(store, args.model, registry=settings.registry):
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

    try:
        asyncio.run(run())
    except (PullError, ValueError) as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_list(args, settings) -> int:
    store = Store(settings.models_dir)
    rows = [
        (m.name.display, m.id, _size(m.size), m.modified.astimezone().strftime("%Y-%m-%d %H:%M"))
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
    print(f"{'NAME':32} {'VRAM':>9} {'CONTEXT':>8}  UNTIL")
    for m in models:
        print(f"{m['name']:32} {_size(m['size_vram']):>9} {m['context_length']:>8}  {m['expires_at'] or 'forever'}")
    return 0


class AdminClient:
    """Talks to the admin API over its Unix socket."""

    def __init__(self, settings):
        import httpx

        self.socket = settings.admin_socket
        self.http = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(self.socket)), base_url="http://sallm", timeout=600
        )

    def call(self, method: str, path: str, **kwargs):
        import httpx

        try:
            resp = self.http.request(method, path, **kwargs)
        except httpx.TransportError:
            raise SystemExit(f"error: no server on {self.socket} (is `sallm-server serve` running?)") from None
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
        print(f"applies on next load; run `sallm-server reload {r['model']}` to apply now")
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
            raise SystemExit("usage: sallm-server priority set --model MODEL CLASS|default")
        value = None if args.value == "default" else args.value
        r = client.call("POST", "/admin/set", json={"model": args.model, "key": "priority", "value": value})
        print(f"{r['model']}: priority = {r['value'] or 'default'} (applies now)")
        return 0
    r = client.call("GET", "/admin/scheduler")
    print(f"classes, highest first: {', '.join(r['classes'])}")
    print("order: header X-Sallm-Priority, then client rules, then model rules / model priority, "
          f"then default ({r['default_priority']})")
    print("rules:" if r["rules"] else "rules: none (sallm-server priority add --client NAME CLASS)")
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
            raise SystemExit("usage: sallm-server scheduler KEY VALUE ('default' resets it)")
        r = client.call("POST", "/admin/scheduler/set", json={"key": args.key, "value": args.value})
        print(f"{r['key']} = {'default' if r['value'] is None else r['value']} (applies now)")
        return 0
    k = client.call("GET", "/admin/scheduler")["knobs"]
    for key, value in k.items():
        if key in ("min_residency", "cooldown", "load_wait"):
            value = _duration(value)
        elif isinstance(value, bool):
            value = "on" if value else "off"
        elif isinstance(value, float):
            value = f"{value:g}"
        print(f"{key:18} {value}")
    st = client.call("GET", "/admin/state")
    for w in st.get("warm") or []:
        parked = w.get("parked")
        cached = "" if w.get("residency") is None else f", weights {100 * w['residency']:.0f}% cached"
        what = f"{parked['tokens']} tokens parked" if parked else "nothing parked"
        print(f"warm: {w['name']} ({what}{cached}, {_duration(w['cooldown_left'])} left)")
    return 0


def cmd_config(args, settings) -> int:
    client = AdminClient(settings)
    if args.action == "reload":
        r = client.call("POST", "/admin/config/reload")
        print(f"reloaded {r['path']}")
        for name in r["pending_restart"]:
            print(f"  {name}: settings changed, applies on reload (`sallm-server reload {name}`)")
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
        print("no pinned copy yet: `sallm-server engine install`")
    return 0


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
        settings = load_settings(args.config or (user_home / ".config/sallm-server/config.yaml"))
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
    parser = argparse.ArgumentParser(prog="sallm-server")
    parser.add_argument("--config", help="YAML settings file")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve", help="run the API server")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p = sub.add_parser("pull", help="download a model")
    p.add_argument("model")
    sub.add_parser("list", help="list downloaded models")
    p = sub.add_parser("rm", help="delete a model")
    p.add_argument("model")
    sub.add_parser("ps", help="list loaded models")
    for name, text in (("load", "load a model now"), ("unload", "unload a model now"),
                       ("reload", "restart a loaded model with its current settings")):
        sub.add_parser(name, help=text).add_argument("model")
    p = sub.add_parser("set", help="change a model setting (saved to the config file)",
                       description="Keys: device (CUDA0, CUDA1, CUDA0,CUDA1), ctx_size (e.g. 16384 or 16k), "
                                   "parallel, keep_alive (e.g. 30m, -1 = never unload), draft (on/off: "
                                   "speculative decoding with the model's draft layer), extra_args "
                                   "(put -- before values starting with -). "
                                   "Value 'default' (or none) removes the override.")
    p.add_argument("model")
    p.add_argument("key", choices=["device", "ctx_size", "parallel", "keep_alive", "draft", "pin", "priority",
                                   "extra_args"])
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
    p.add_argument("--client", help="glob on the X-Sallm-Client header")
    p.add_argument("--addr", help="glob on the source address")
    p.add_argument("--user-agent", dest="user_agent", help="glob on the User-Agent header")
    p.add_argument("--model", help="glob on the model name (set: the model)")
    p = sub.add_parser("scheduler", help="show or change scheduler settings",
                       description="Keys: min_residency, cooldown, load_wait (durations, e.g. 2m), parking, "
                                   "move_to_fit, affinity (on/off), park_ram_gb, page_cache_gb, ram_reserve_gb, "
                                   "park_min_tokens, default_priority. Value 'default' resets one.")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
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
    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    handler = {
        "serve": cmd_serve, "pull": cmd_pull, "list": cmd_list, "rm": cmd_rm, "ps": cmd_ps,
        "load": cmd_load, "unload": cmd_unload, "reload": cmd_reload, "set": cmd_set,
        "pin": cmd_pin, "unpin": cmd_pin, "priority": cmd_priority, "scheduler": cmd_scheduler,
        "config": cmd_config, "top": cmd_top, "engine": cmd_engine, "import-ollama": cmd_import,
    }
    return handler[args.command](args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
