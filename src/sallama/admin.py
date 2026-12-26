"""Admin API for the terminal UI and the CLI. Served on a Unix socket only.

Everything the UI shows or changes goes through here, so it always reflects
what the running server believes, not what a file on disk says.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__, config_edit, modules
from .config import SPEECH_KINDS, Settings, load_settings
from .engine import EngineError
from .gpu import gpu_status, ram_status, rss
from .manager import ModelManager
from .names import ModelName
from .pull import pull
from .scheduler import PRIORITIES
from .store import ModelNotFound, Store



def parent_pid(pid: int) -> int:
    """The parent of *pid* (from /proc), or 0 when it cannot be read."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return 0

def _tail(path: Path, lines: int) -> list[str]:
    """Last ``lines`` lines of a file, reading only its end."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - lines * 400))
            text = f.read().decode(errors="replace")
    except FileNotFoundError:
        return []
    return list(deque(text.splitlines(), maxlen=lines))


def _log_name(model: str) -> str:
    return f"{model.replace('/', '_').replace(':', '_')}.log"


def create_admin_app(settings: Settings, store: Store, manager: ModelManager) -> FastAPI:
    app = FastAPI(title="sallama admin", version=__version__)

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    @app.exception_handler(ModelNotFound)
    async def _nf(request: Request, exc: ModelNotFound):
        return error(404, str(exc))

    @app.exception_handler(ValueError)
    async def _bad(request: Request, exc: ValueError):
        return error(400, str(exc))

    @app.exception_handler(EngineError)
    async def _engine(request: Request, exc: EngineError):
        return error(500, str(exc))

    @app.exception_handler(TimeoutError)
    async def _timeout(request: Request, exc: TimeoutError):
        return error(409, str(exc))

    async def body(request: Request) -> dict:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            raise ValueError("invalid JSON body") from None
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def model_name(data: dict) -> str:
        name = data.get("model")
        if not name:
            raise ValueError("model is required")
        return store.get(str(name)).name.display  # canonical, or 404

    def overrides(name: str) -> dict:
        own = settings.models.get(name)
        if own is None:
            return {}
        out = {k: getattr(own, k) for k in ("device", "ctx_size", "parallel", "keep_alive", "draft") if getattr(own, k) is not None}
        if own.extra_args:
            out["extra_args"] = own.extra_args
        for k in ("pin", "priority", "offload", "ctx_max"):
            if getattr(own, k) is not None:
                out[k] = getattr(own, k)
        return out

    def queue_info(name: str, now: float) -> dict:
        waiting = manager.queue(name)
        return {
            "queue": len(waiting),
            "oldest_wait": round(now - min(since for since, _ in waiting), 1) if waiting else None,
            "queue_classes": sorted({p for _, p in waiting}, key=PRIORITIES.index) if waiting else [],
        }

    def knobs() -> dict:
        sch = settings.scheduler
        return {
            "min_residency": sch.min_residency, "cooldown": sch.cooldown, "parking": sch.parking,
            "park_dir": str(sch.park_dir), "park_ram_gb": sch.park_ram_bytes / 1e9,
            "page_cache_gb": sch.page_cache_bytes / 1e9, "ram_reserve_gb": sch.ram_reserve_bytes / 1e9,
            "move_to_fit": sch.move_to_fit, "load_wait": sch.load_wait,
            "affinity": sch.affinity, "park_min_tokens": sch.park_min_tokens,
            "congestion_log_days": sch.congestion_log_days, "request_log_days": sch.request_log_days,
            "self_tune": sch.self_tune, "slots_max": sch.slots_max,
            "safety_adaptive": sch.safety_adaptive,
            "safety_max_gb": sch.safety_max_bytes / 1e9,
            "on_congestion": ",".join(sch.on_congestion), "substitute_after": sch.substitute_after,
            "breaker_threshold": sch.breaker_threshold, "breaker_window": sch.breaker_window,
            "breaker_cooldown": sch.breaker_cooldown, "substitute_report": sch.substitute_report,
            "cpu_kinds": ",".join(sch.cpu_kinds), "cpu_max_gb": sch.cpu_max_bytes / 1e9,
            "auto_demote": sch.auto_demote, "auto_demote_threshold": sch.auto_demote_threshold,
            "offload": sch.offload, "offload_max_ram_gb": sch.offload_max_ram_bytes / 1e9,
            "offload_protect": sch.offload_protect, "ctx_max": sch.ctx_max,
            "default_priority": settings.default_priority,
        }

    def after_settings_change() -> list[str]:
        """Apply what takes effect at once to loaded models (keep_alive, pins)."""
        for item in manager.running():
            item.keep_alive = manager.default_keep_alive(item.model, item.extra_instance)
        for m in store.list():
            name = m.name.display
            if manager.pinned(m) and name not in manager._loaded and name not in manager.loading:
                manager._spawn(manager._load_pin(name))
        return [i.key for i in manager.running() if manager.pending_restart(i)]

    # ── read ─────────────────────────────────────────────────────────────
    @app.get("/admin/state")
    async def state():
        gpus, ram = await asyncio.gather(asyncio.to_thread(gpu_status), asyncio.to_thread(ram_status))
        loaded = []
        now = time.time()
        for item in manager.running():
            name = item.key  # the model, or model@device for an extra speech instance
            pid = item.engine.pid
            on = [g["index"] for g in gpus if pid in g["pids"]]
            act = manager.activity[name]
            loaded.append({
                "name": name,
                "kind": item.spec.kind,
                "speech": item.spec.kind in SPEECH_KINDS,
                "source": item.spec.source,  # speech: the model the worker loads
                "state": "busy" if item.inflight else "idle",
                "pinned": manager.pinned(item.model),
                "priority": act.top_at_now(now) if act.at else None,
                "rate_per_min": round(act.rate_at(now) * 60, 2),
                "score": manager.score(name, gpus),
                "auto_placed": item.auto_placed,
                "restored_tokens": item.restored_tokens,
                "sessions": manager.slot_info(item),
                "parks": item.parks,
                "restores": item.restores,
                "parked": manager.parking.summary(name),
                **queue_info(name, now),
                "inflight": item.inflight,
                "slots": item.spec.parallel,
                "ctx_size": item.spec.ctx_size,
                "ctx_grown": manager.ctx_want.get(name, 0) >= item.spec.ctx_size > 0,
                "cpu_moe": item.spec.cpu_moe,  # layers whose experts are in RAM
                "split": list(item.spec.split),  # % of each GPU, when sallama chose it
                "offloaded": manager.offloaded_bytes(item),
                "device": item.spec.device,
                "gpus": on,
                "vram": sum(g["pids"].get(pid, 0) for g in gpus) if pid else 0,
                "ram": rss(pid),
                "pid": pid,
                "loaded_at": item.engine.loaded_at,
                "load_seconds": round(item.engine.load_seconds, 1),
                "expires_at": item.expires_at,
                "keep_alive": item.keep_alive,
                "pending_restart": manager.pending_restart(item),
                **manager.stats.per_model(name),
            })
        for name in sorted(manager.loading):
            loaded.append({"name": name, "state": "loading", **queue_info(name, now)})
        for name in sorted(manager.unloading):
            loaded.append({"name": name, "state": "unloading", "queue": 0})
        warm = []
        for name in manager.warm_models():
            at = manager.unloaded_at.get(name)
            parked = manager.parking.summary(name)
            started = at or (parked or {}).get("saved_at") or now
            warm.append({
                "name": name, "unloaded_at": at,
                "cooldown_left": max(0.0, started + settings.scheduler.cooldown - now),
                "parked": parked, "residency": manager.residency.get(name),
            })
        ours = {item["pid"] for item in loaded if item.get("pid")}
        for g in gpus:
            # An engine still loading has no row with a pid yet, but it is our
            # child: count it as starting, not as another process's memory.
            starting = {pid for pid in g["pids"] if pid not in ours and parent_pid(pid) == os.getpid()}
            g["starting"] = sum(g["pids"][pid] for pid in starting)
            g["others"] = sum(used for pid, used in g["pids"].items() if pid not in ours and pid not in starting)
            g["pids"] = {str(k): v for k, v in g["pids"].items()}
        return {
            "version": __version__,
            "started_at": manager.started_at,
            "now": time.time(),
            "listen": f"{settings.host}:{settings.port}",
            "config_path": str(settings.config_path),
            "gpus": gpus,
            "ram": ram,
            "loaded": loaded,
            "warm": warm,
            "load_queue": [{"priority": p, "wait": round(now - since, 1)} for p, since in manager._load_gate.waiting()],
            "parking": {"enabled": settings.scheduler.parking, "ram_bytes": manager.parking.ram_bytes(),
                        "budget": settings.scheduler.park_ram_bytes},
            "recent": manager.stats.summary(300),
        }

    @app.get("/admin/models")
    async def models():
        loaded = {item.model.name.display for item in manager.running()}
        out = []
        for m in sorted(store.list(), key=lambda m: m.name.display):
            name = m.name.display
            try:
                kind = manager.kind(m)
                eff = settings.model_settings(name, kind)
                spec = manager.spec(m)
                eff.device = spec.device
                if modules.is_module(m):  # it has defaults of its own
                    eff.ctx_size, eff.parallel, eff.extra_args = spec.ctx_size, spec.parallel, spec.extra_args
            except Exception as exc:  # unreadable weights: still list it
                out.append({"name": name, "size": m.size, "kind": "?", "error": str(exc)})
                continue
            out.append({
                "name": name,
                "id": m.id,
                "size": m.size,
                "modified": m.modified.timestamp(),
                "kind": kind,
                "speech": kind in SPEECH_KINDS,
                "vision": store.projector_path(m) is not None and kind != "embedding",
                "draft": store.draft_path(m) is not None and kind != "embedding" and eff.draft is not False,
                "loaded": name in loaded,
                "temperature": manager.temperature(name),
                "residency": manager.residency.get(name),
                "parked": manager.parking.summary(name),
                "settings": {
                    "device": eff.device, "ctx_size": eff.ctx_size, "parallel": eff.parallel,
                    "keep_alive": -1 if eff.pin else eff.keep_alive, "extra_args": eff.extra_args,
                    "pin": bool(eff.pin), "priority": eff.priority or settings.default_priority,
                    "offload": eff.offload or settings.scheduler.offload,
                    "ctx_max": eff.ctx_max or settings.scheduler.ctx_max,
                },
                "overrides": overrides(name),
            })
        return {"models": out}

    @app.get("/admin/requests")
    async def requests(limit: int = 50, kind: str | None = "request", q: str | None = None):
        """Recent requests (or loads/unloads), newest last; ``q`` filters by
        model or client (substring)."""
        events = manager.stats.recent(5000, kind=kind or None)
        if q:
            ql = q.lower()
            events = [e for e in events if ql in e["model"].lower() or ql in (e.get("client") or "").lower()]
        return {"requests": events[-max(1, min(limit, 1000)):]}

    @app.get("/admin/scheduler")
    async def scheduler_state():
        pins = [m.name.display for m in store.list() if manager.pinned(m)]
        model_rules = {name: own.priority for name, own in settings.models.items() if own.priority}
        return {
            "classes": list(PRIORITIES),
            "default_priority": settings.default_priority,
            "rules": [{"index": i + 1, **r.as_dict()} for i, r in enumerate(settings.priority_rules)],
            "model_priorities": model_rules,
            "pins": pins,
            "knobs": knobs(),
        }

    @app.get("/admin/congestion")
    async def congestion(since: float = 24 * 3600, model: str | None = None, recent: int = 50):
        """Memory congestion over the last ``since`` seconds: counts per model,
        recent events, estimate error and recommendations (M6)."""
        start = time.time() - max(1.0, since)
        data = await asyncio.to_thread(manager.congestion.summary, start, model, max(1, min(recent, 1000)))
        gpus = await asyncio.to_thread(manager._gpu_reader)
        data["recommendations"] = [*manager.demote_suggestions(), *data["recommendations"]]
        return {**data, "window": since,
                "safety": {g["index"]: manager.safety(g["index"]) for g in gpus},
                "breakers": [b.as_dict(time.time()) for b in manager.breakers.values()],
                "ladder_steps": ["refuse", *sorted(manager.fallbacks)],
                "reserved": manager.outstanding_work(gpus),
                "totals_since_start": [
            {"model": m, "reason": r, "count": n} for (m, r), n in sorted(manager.congestion.totals.items())]}

    @app.get("/admin/history")
    async def history(since: float = 24 * 3600, model: str | None = None):
        """The request log over the last ``since`` seconds, per model (M8)."""
        start = time.time() - max(1.0, since)
        return {**await asyncio.to_thread(manager.reqlog.summary, start, model), "window": since,
                "path": str(manager.reqlog.path), "keep_days": settings.scheduler.request_log_days,
                "self_tune": settings.scheduler.self_tune, "learned": manager.learned.summary(),
                "advice": manager.slot_advice(), "tuner": manager.tuner_report,
                "knob_changes": await asyncio.to_thread(manager.reqlog.knob_changes, start),
                "changes": await asyncio.to_thread(manager.reqlog.changes, start)}

    @app.post("/admin/tune")
    async def tune():
        """Run the nightly tuner now (tuner.py); its changes follow ``self_tune``."""
        return await manager.tune()

    @app.get("/admin/watch")
    async def watch():
        """Better models than ours, as of the last daily check (M9)."""
        return {**manager.watch.report(), "samples_kept": len(await asyncio.to_thread(manager.samples.read))}

    @app.post("/admin/watch/run")
    async def watch_run():
        """Check now: about half a minute."""
        return await manager.watch.run()

    @app.post("/admin/watch/dismiss")
    async def watch_dismiss(request: Request):
        """{"what": number, candidate or our model} hides it until its
        next version; {"restore": true} shows all again."""
        data = await body(request)
        if data.get("restore"):
            return {"restored": manager.watch.restore()}
        return {"dismissed": manager.watch.dismiss(str(data.get("what") or ""))}

    @app.post("/admin/watch/set")
    async def watch_set(request: Request):
        """{"key": "enabled" | "samples", "value": ...}, saved to the config.
        Turning samples off deletes the ones kept."""
        data = await body(request)
        key = str(data.get("key", ""))
        stored = config_edit.set_watch_option(settings.config_path, key, data.get("value"))
        settings.apply(load_settings(settings.config_path))
        gone = await asyncio.to_thread(manager.samples.clear) if key == "samples" and stored == 0 else 0
        return {"key": key, "value": stored, "deleted": gone}

    @app.post("/admin/watch/trial")
    async def watch_trial(request: Request):
        """{"model": candidate, "against": ours}: pull it and ask both the same
        questions. Streams progress like a pull; the last line has the result."""
        data = await body(request)
        candidate, against = manager.watch.pair(str(data.get("model") or ""), data.get("against"))

        async def events():
            try:
                async for event in manager.trial.run(candidate, against):
                    if "result" in event:
                        manager.watch.add_trial(event["result"])
                    yield json.dumps(event) + "\n"
            except Exception as exc:
                yield json.dumps({"error": str(exc) or type(exc).__name__}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/admin/congestion/apply")
    async def congestion_apply(request: Request):
        """Apply a demote recommendation: {"model": name} moves it to the CPU
        (device cpu and pin written to the config)."""
        return await manager.demote(model_name(await body(request)), by="admin")

    @app.post("/admin/congestion/reset")
    async def congestion_reset(request: Request):
        """Close circuit breakers: {"model": name} for one, {} for all."""
        data = await body(request)
        return {"closed": manager.reset_breaker(data.get("model") or None)}

    @app.get("/admin/logs")
    async def logs(model: str | None = None, lines: int = 200):
        lines = max(1, min(lines, 5000))
        if model:
            name = store.get(model).name.display
            path = settings.logs_dir / _log_name(name)
        else:
            path = settings.logs_dir / "server.log"
        return {"path": str(path), "lines": _tail(path, lines)}

    @app.get("/admin/config")
    async def config():
        path = settings.config_path
        return {"path": str(path), "exists": path.exists(), "text": path.read_text() if path.exists() else ""}

    # ── act ──────────────────────────────────────────────────────────────
    @app.post("/admin/load")
    async def load(request: Request):
        name = model_name(await body(request))
        item = await manager.load(name, force=True)  # an operator's load: past an open breaker
        return {"model": name, "load_seconds": round(item.engine.load_seconds, 1)}

    @app.post("/admin/unload")
    async def unload(request: Request):
        name = model_name(await body(request))
        if not await manager.unload_all(name):
            busy = any(i.model.name.display == name or i.key == name for i in manager.running())
            return error(409, f"{name} is busy") if busy else {"model": name, "unloaded": False}
        return {"model": name, "unloaded": True}

    @app.post("/admin/reload")
    async def reload_model(request: Request):
        data = await body(request)
        name = model_name(data)
        done = await manager.reload(name, timeout=float(data.get("timeout", 120)))
        return {"model": name, "reloaded": done}

    @app.post("/admin/set")
    async def set_option(request: Request):
        data = await body(request)
        name = model_name(data)
        key = str(data.get("key", ""))
        stored = config_edit.set_model_option(settings.config_path, name, key, data.get("value"))
        restart = settings.apply(load_settings(settings.config_path))
        loaded = next((i for i in manager.running() if i.model.name.display == name), None)
        after_settings_change()
        return {
            "model": name, "key": key, "value": stored,
            "applies": config_edit.SETTABLE[key],
            "pending_restart": bool(loaded and manager.pending_restart(loaded)),
            "server_restart_needed": restart,
        }

    @app.post("/admin/config/reload")
    async def config_reload():
        new = load_settings(settings.config_path)
        restart = settings.apply(new)
        return {
            "path": str(settings.config_path),
            "pending_restart": after_settings_change(),
            "server_restart_needed": restart,
        }

    @app.post("/admin/scheduler/set")
    async def scheduler_set(request: Request):
        data = await body(request)
        key = str(data.get("key", ""))
        stored = config_edit.set_scheduler_option(settings.config_path, key, data.get("value"))
        settings.apply(load_settings(settings.config_path))
        return {"key": key, "value": stored, "knobs": knobs()}

    @app.post("/admin/priority")
    async def priority_rules(request: Request):
        """{"action": "add", "rule": {client|addr|user_agent|model: glob, priority}}
        or {"action": "remove", "index": n} (1-based, as listed)."""
        data = await body(request)
        action = data.get("action")
        if action == "add":
            rule = config_edit.add_priority_rule(settings.config_path, data.get("rule") or {})
        elif action == "remove":
            try:
                index = int(data.get("index"))
            except (TypeError, ValueError):
                raise ValueError("index must be a number") from None
            rule = config_edit.remove_priority_rule(settings.config_path, index - 1)
        else:
            raise ValueError('action must be "add" or "remove"')
        settings.apply(load_settings(settings.config_path))
        return {"action": action, "rule": rule,
                "rules": [{"index": i + 1, **r.as_dict()} for i, r in enumerate(settings.priority_rules)]}

    @app.post("/admin/pull")
    async def admin_pull(request: Request):
        name = str((await body(request)).get("model") or "")
        ModelName.parse(name)

        async def events():
            try:
                async for event in pull(store, name, registry=settings.registry):
                    yield json.dumps(event) + "\n"
            except Exception as exc:
                yield json.dumps({"error": str(exc)}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/admin/delete")
    async def delete(request: Request):
        name = model_name(await body(request))
        if any(i.model.name.display == name for i in manager.running()):
            if not await manager.unload_all(name):
                return error(409, f"{name} is busy; try again when idle")
        store.delete(ModelName.parse(name))
        return {"model": name, "deleted": True}

    return app
