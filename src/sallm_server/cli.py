"""Command line: ``sallm-server serve | pull | list | rm | ps``."""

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


def cmd_serve(args, settings) -> int:
    import uvicorn

    from .api import create_app

    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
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
    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    handler = {"serve": cmd_serve, "pull": cmd_pull, "list": cmd_list, "rm": cmd_rm, "ps": cmd_ps}
    return handler[args.command](args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
