"""``sallama top``: monitor and manage a running server from a terminal.

A client of the admin API (Unix socket); it reads and changes nothing else.
Tabs: Overview (GPUs, RAM, loaded models with queues, warm models, recent
counts), Models (store, settings, temperature; load/unload/reload/edit/pin/
pull/delete), Requests (live list, filter by model or client), Config
(priority rules, pins, scheduler knobs), Logs (server or one model),
Congestion (M6: what ran out of GPU memory and why, circuit breakers, safety
margins, recommendations; b closes a breaker, A applies a recommendation).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button, DataTable, Footer, Input, Label, ProgressBar, RichLog, Select, Static, TabbedContent, TabPane,
)

from . import tui_theme as T
from .config import Settings
from .tui_theme import PRIO_STYLE, TEMP_STYLE, label, sep, tag


def _quiet_on_exit(fn):
    """A refresh that finishes after the screen is gone (app closing) just stops."""
    import functools

    from textual.css.query import NoMatches

    @functools.wraps(fn)
    async def wrapper(self, *args, **kwargs):
        try:
            return await fn(self, *args, **kwargs)
        except NoMatches:
            return None

    return wrapper


# ── formatting ───────────────────────────────────────────────────────────────

def size(n: float | None) -> str:
    if not n:
        return "-"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1000
    return str(n)


def gib(n: float) -> str:
    return f"{n / 2**30:.1f}"


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 0:
        return "never"
    s = int(seconds)
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{s // 60}m"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def bar(used: float, total: float, width: int = 20) -> Text:
    frac = used / total if total else 0.0
    filled = round(frac * width)
    style = T.OK if frac < 0.7 else T.WARN if frac < 0.9 else T.BAD
    return Text("▰" * filled, style=style) + Text("▱" * (width - filled), style=T.RULE)


# ── admin client ─────────────────────────────────────────────────────────────

class AdminError(Exception):
    pass


class Admin:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.socket = settings.admin_socket
        self.http = httpx.AsyncClient(
            transport=transport or httpx.AsyncHTTPTransport(uds=str(self.socket)),
            base_url="http://sallama", timeout=600,
        )

    async def call(self, method: str, path: str, **kwargs):
        try:
            resp = await self.http.request(method, path, **kwargs)
        except httpx.TransportError:
            raise AdminError(f"no server on {self.socket}") from None
        data = resp.json()
        if resp.status_code >= 400:
            raise AdminError(str(data.get("error", data)))
        return data


# ── dialogs ──────────────────────────────────────────────────────────────────

class Confirm(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, question: str):
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog") as box:
            box.border_title = "// CONFIRM"
            yield Label(self.question)
            with Horizontal(classes="buttons"):
                yield Button("YES", variant="error", id="yes")
                yield Button("NO", id="no")

    @on(Button.Pressed)
    def done(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class AskText(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, question: str, placeholder: str = ""):
        super().__init__()
        self.question, self.placeholder = question, placeholder

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog") as box:
            box.border_title = "// INPUT"
            yield Label(self.question)
            yield Input(placeholder=self.placeholder)
            with Horizontal(classes="buttons"):
                yield Button("OK", variant="primary", id="ok")
                yield Button("CANCEL", id="cancel")

    @on(Input.Submitted)
    def submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip() or None)

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed) -> None:
        self.dismiss(self.query_one(Input).value.strip() or None if event.button.id == "ok" else None)


EDITABLE = [
    ("device", "GPU(s): CUDA0, CUDA1 or CUDA0,CUDA1"),
    ("ctx_size", "context tokens, e.g. 32768 or 16k"),
    ("parallel", "slots (requests at once)"),
    ("keep_alive", "unload after idle, e.g. 30m; -1 = never"),
    ("priority", "class of its requests: speech, interactive, helper or batch"),
    ("offload", "experts in RAM when memory is short: auto, off, or a number of layers"),
    ("ctx_max", "largest context it may grow to, e.g. 128k"),
]

def prio(p: str | None) -> Text:
    return Text(p or "-", style=PRIO_STYLE.get(p or "", ""))


def clock(ts: float) -> str:
    import time as _t

    return _t.strftime("%H:%M:%S", _t.localtime(ts))


class EditModel(ModalScreen[dict | None]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    """Per-model overrides. Empty = use the default (shown as placeholder)."""

    def __init__(self, model: dict):
        super().__init__()
        self.model = model

    def compose(self) -> ComposeResult:
        own, eff = self.model.get("overrides") or {}, self.model.get("settings") or {}
        with Vertical(classes="dialog wide") as box:
            box.border_title = "// EDIT MODEL"
            yield Label(Text.assemble((self.model["name"], f"bold {T.NEON}"), " ", tag(self.model["kind"]),
                                      ("   empty field = default", T.MUTED)))
            with Grid(classes="form"):
                for key, help_text in EDITABLE:
                    yield Label(key.upper())
                    value = own.get(key)
                    shown = "" if value is None else str(value)
                    default = eff.get(key)
                    yield Input(shown, placeholder=f"default: {duration(default) if key == 'keep_alive' else default}",
                                id=f"f_{key}", tooltip=help_text)
            yield Label("device, ctx_size, parallel apply on next load (r reloads); keep_alive, priority at once.",
                        classes="hint")
            with Horizontal(classes="buttons"):
                yield Button("SAVE", variant="primary", id="save")
                yield Button("CANCEL", id="cancel")

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "save":
            self.dismiss(None)
            return
        own = self.model.get("overrides") or {}
        changes = {}
        for key, _ in EDITABLE:
            new = self.query_one(f"#f_{key}", Input).value.strip()
            old = "" if own.get(key) is None else str(own[key])
            if new != old:
                changes[key] = new or None
        self.dismiss(changes)


# ── the app ──────────────────────────────────────────────────────────────────

class SallamaTop(App):
    TITLE = "sallama"
    CSS = f"""
    Screen {{ background: {T.PAGE}; overflow: hidden; }}
    TabbedContent {{ height: 1fr; }}
    #status {{ height: 2; padding: 0 1; background: {T.PANEL}; border-bottom: hkey {T.NEON} 55%; }}
    #gpus {{ height: auto; padding: 1 1 0 1; }}
    #recent {{ height: 1; padding: 0 1; color: $text-muted; }}
    #warm {{ height: auto; max-height: 6; padding: 0 1; }}
    #reqbar {{ height: auto; }}
    #reqbar Input {{ width: 40; }}
    #knobs {{ height: auto; max-height: 12; }}
    #found, #held {{ height: auto; max-height: 12; }}
    #found_why {{ padding: 1 1; }}
    #rules {{ height: 1fr; }}
    .section {{ padding: 1 1 0 1; }}

    Tabs {{ background: {T.PANEL}; }}
    Tab {{ color: {T.DIM}; text-style: none; padding: 0 2; }}
    Tab:hover {{ color: {T.TEXT}; }}
    Tab.-active {{ color: {T.NEON}; text-style: bold; }}
    Tabs:focus Tab.-active {{ background: {T.NEON} 10%; }}
    Tabs Underline > .underline--bar {{ color: {T.NEON}; background: {T.RULE}; }}

    DataTable {{ height: 1fr; background: {T.PAGE}; scrollbar-size-vertical: 1; }}
    DataTable > .datatable--header {{ background: {T.PANEL}; color: {T.NEON}; text-style: bold; }}
    DataTable > .datatable--header-hover {{ background: {T.PANEL}; }}
    DataTable:focus > .datatable--cursor {{ background: {T.FILL}; color: #ffffff; text-style: bold; }}
    DataTable > .datatable--cursor {{ background: {T.FILL} 45%; color: {T.TEXT}; }}
    DataTable > .datatable--hover {{ background: {T.NEON} 6%; }}

    #pull {{ height: auto; display: none; padding: 0 1; }}
    #pull.active {{ display: block; }}
    ProgressBar Bar > .bar--bar {{ color: {T.NEON}; background: {T.RULE}; }}
    ProgressBar Bar > .bar--complete {{ color: {T.TOXIC}; }}
    #logbar {{ height: auto; }}
    #logbar Select {{ width: 50; }}
    RichLog {{ height: 1fr; background: {T.PAGE}; }}

    Input {{ background: {T.RAISED}; border: tall {T.NEON} 28%; }}
    Input:focus {{ border: tall {T.NEON}; }}
    Input > .input--placeholder {{ color: {T.DIM} 70%; }}
    SelectCurrent {{ background: {T.RAISED}; border: tall {T.NEON} 28%; }}
    Select:focus > SelectCurrent {{ border: tall {T.NEON}; }}
    SelectOverlay {{ background: {T.PANEL}; border: solid {T.NEON} 55%; }}

    Button {{ background: {T.NEON} 6%; color: {T.TEXT}; border: tall {T.NEON} 28%; text-style: bold;
              min-width: 10; height: 3; }}
    Button:hover {{ background: {T.NEON} 14%; border: tall {T.NEON} 85%; }}
    Button:focus {{ border: tall {T.NEON}; text-style: bold; }}
    Button.-active {{ background: {T.NEON} 22%; border: tall {T.NEON}; }}
    Button.-primary {{ color: {T.NEON}; border: tall {T.NEON} 70%; }}
    Button.-primary:hover, Button.-primary:focus {{ background: {T.NEON} 14%; border: tall {T.NEON}; }}
    Button.-error {{ color: {T.RED}; background: {T.RED} 8%; border: tall {T.RED} 60%; }}
    Button.-error:hover, Button.-error:focus {{ background: {T.RED} 16%; border: tall {T.RED}; }}

    .dialog {{ width: 70; height: auto; padding: 1 2; background: {T.PAGE};
               border: solid {T.NEON} 85%; border-title-color: {T.HOT}; border-title-style: bold; }}
    .dialog.wide {{ width: 90; }}
    .form {{ grid-size: 2; grid-columns: 14 1fr; grid-rows: 3; height: auto; margin: 1 0; }}
    .form Label {{ padding: 1 0; color: {T.DIM}; text-style: bold; }}
    .hint {{ color: $text-muted; }}
    .buttons {{ height: auto; align-horizontal: right; margin-top: 1; }}
    .buttons Button {{ margin-left: 1; }}
    ModalScreen {{ align: center middle; background: {T.VOID} 70%; }}

    Footer {{ background: {T.PANEL}; }}
    Toast {{ background: {T.PANEL}; border-left: outer {T.NEON}; }}
    Toast.-error {{ border-left: outer {T.RED}; }}
    Toast.-warning {{ border-left: outer {T.VOLT}; }}
    Tooltip {{ background: {T.PANEL}; color: {T.TEXT}; border: round {T.NEON} 60%; }}
    """
    BINDINGS = [
        Binding("1", "tab('overview')", "Overview"),
        Binding("2", "tab('models')", "Models"),
        Binding("3", "tab('requests')", "Requests"),
        Binding("4", "tab('config')", "Config"),
        Binding("5", "tab('logs')", "Logs"),
        Binding("6", "tab('congestion')", "Congestion"),
        Binding("7", "tab('watch')", "Watch"),
        Binding("l", "load", "Load"),
        Binding("u", "unload", "Unload"),
        Binding("r", "reload", "Reload"),
        Binding("e", "edit", "Edit"),
        Binding("P", "pin", "Pin"),
        Binding("a", "add_rule", "Add rule", show=False),
        Binding("x", "remove_rule", "Remove rule", show=False),
        Binding("b", "reset_breaker", "Close breaker", show=False),
        Binding("A", "apply_advice", "Apply advice", show=False),
        Binding("c", "check_models", "Check now", show=False),
        Binding("i", "dismiss_finding", "Dismiss", show=False),
        Binding("p", "pull", "Pull"),
        Binding("d", "delete", "Delete"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__()
        self.register_theme(T.PAWN)
        self.theme = T.THEME_NAME
        self.admin = Admin(settings, transport)
        self.models: list[dict] = []
        self.loaded: list[dict] = []
        self.log_source = ""

    def compose(self) -> ComposeResult:
        yield Static(Text("♟ // SALLAMA   connecting…", style=T.NEON), id="status")
        with TabbedContent(initial="overview"):
            with TabPane("OVERVIEW", id="overview"):
                yield Static(id="gpus")
                yield DataTable(id="loaded", cursor_type="row")
                yield Static(id="warm")
                yield Static(id="recent")
            with TabPane("MODELS", id="models"):
                with Vertical(id="pull"):
                    yield Label("", id="pull_label")
                    yield ProgressBar(id="pull_bar", show_eta=False)
                yield DataTable(id="store", cursor_type="row")
            with TabPane("REQUESTS", id="requests"):
                with Horizontal(id="reqbar"):
                    yield Input(placeholder="filter: model or client", id="reqfilter")
                yield DataTable(id="reqs", cursor_type="row")
            with TabPane("CONFIG", id="config"):
                yield Static(label("Scheduler", "e edits the selected value"), classes="section")
                yield DataTable(id="knobs", cursor_type="row")
                yield Static(label("Priority rules",
                                   "a adds · x removes · first match wins · client rules before model rules"),
                             classes="section")
                yield DataTable(id="rules", cursor_type="row")
                yield Static(id="pins")
            with TabPane("LOGS", id="logs"):
                with Horizontal(id="logbar"):
                    yield Select([("server", "")], value="", allow_blank=False, id="logsel")
                yield RichLog(id="log", wrap=False, highlight=False, max_lines=2000)
            with TabPane("CONGESTION", id="congestion"):
                yield Static(id="cong_head")
                yield Static(label("Models, last 24 h", "b closes the selected model's circuit breaker"),
                             classes="section")
                yield DataTable(id="cong", cursor_type="row")
                yield Static(label("Recommendations", "A applies the selected one (moves a model to the CPU)"),
                             classes="section")
                yield DataTable(id="advice", cursor_type="row")
                yield Static(label("Recent events"), classes="section")
                yield DataTable(id="cevents", cursor_type="row")
            with TabPane("WATCH", id="watch"):
                yield Static(id="watch_head")
                yield Static(label("Better models", "c checks now · i dismisses one until its next version · p pulls it"),
                             classes="section")
                yield DataTable(id="found", cursor_type="row")
                yield Static(id="found_why")
                yield Static(label("Scored higher, but not for this machine"), classes="section")
                yield DataTable(id="held", cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#loaded", DataTable).add_columns(
            "MODEL", "PRIO", "STATE", "QUEUE", "WAIT", "GPU", "VRAM", "CTX", "SLOTS", "REUSE", "TOK/S",
            "REQ/MIN", "UNLOADS IN", "")
        self.query_one("#store", DataTable).add_columns(
            "MODEL", "KIND", "SIZE", "TEMP", "PIN", "PRIO", "DEVICE", "CTX", "SLOTS", "KEEP", "CHANGED")
        self.query_one("#reqs", DataTable).add_columns(
            "TIME", "CLIENT", "MODEL", "PRIO", "SLOT", "PROMPT", "REUSED", "WAIT", "TIME", "TOK/S", "RESULT")
        self.query_one("#knobs", DataTable).add_columns("SETTING", "VALUE", "MEANING")
        self.query_one("#rules", DataTable).add_columns("#", "CLIENT", "ADDRESS", "USER AGENT", "MODEL", "CLASS")
        self.query_one("#cong", DataTable).add_columns(
            "MODEL", "BREAKER", "FAILED", "OOM", "NO ROOM", "THRASH", "OFFLOAD", "WORK OOM", "SUBST", "CPU",
            "REFUSED", "EST.ERR", "CLIENTS")
        self.query_one("#advice", DataTable).add_columns("KIND", "MODEL", "COUNT", "ADVICE")
        self.query_one("#cevents", DataTable).add_columns("TIME", "REASON", "MODEL", "CLIENT", "DETAIL")
        self.query_one("#found", DataTable).add_columns("", "MODEL", "FOR", "SIZE", "RUNS ON")
        self.query_one("#held", DataTable).add_columns("MODEL", "FOR", "WHY NOT")
        self.found: list[dict] = []
        self.advice: list[dict] = []
        self.knob_rows: list[str] = []
        self.refresh_state()
        self.refresh_models()
        self.set_interval(1.0, self.refresh_requests)
        self.set_interval(3.0, self.refresh_config)
        self.set_interval(1.0, self.refresh_state)
        self.set_interval(5.0, self.refresh_models)
        self.set_interval(2.0, self.refresh_log)
        self.set_interval(3.0, self.refresh_congestion)
        self.set_interval(5.0, self.refresh_watch)
        self.focus_tab("overview")

    # ── polling ──────────────────────────────────────────────────────────
    @work(exclusive=True, group="state")
    @_quiet_on_exit
    async def refresh_state(self) -> None:
        status = self.query_one("#status", Static)
        try:
            st = await self.admin.call("GET", "/admin/state")
        except AdminError as exc:
            status.update(Text.assemble(("♟ // SALLAMA   ", f"bold {T.NEON}"),
                                        (f"✗ LINK DOWN — {exc} — retrying", f"bold {T.BAD}")))
            return
        up = duration(st["now"] - st["started_at"])
        config = st["config_path"].replace(str(Path.home()), "~", 1)
        line = Text.assemble(("♟ ", T.NEON), ("// ", f"bold {T.HOT}"), ("S A L L A M A", f"bold {T.NEON}"),
                             "   ", (f"v{st['version']}", T.TEXT), sep(), ("UP ", T.MUTED), (up, T.TEXT), sep(),
                             (st["listen"], T.TEXT), sep(), ("CONFIG ", T.MUTED), (config, T.TEXT))
        line.no_wrap, line.overflow = True, "ellipsis"
        status.update(line)

        lines = []
        for g in st["gpus"]:
            names = [m["name"] for m in st["loaded"] if g["index"] in (m.get("gpus") or [])]
            line = Text.assemble(
                (f"GPU{g['index']} ", f"bold {T.NEON}"), (f"{g['name']:<12}", T.MUTED), " ", bar(g["used"], g["total"]),
                f" {gib(g['used']):>5}/{gib(g['total'])} GB  {g['util'] if g['util'] is not None else '?':>3}%  "
                f"{g['temp'] if g['temp'] is not None else '?'}°C  ",
            )
            if g["others"] > 2**28:
                line.append_text(tag(f"other processes {gib(g['others'])} GB", T.WARN))
                line.append(" ")
            if g.get("starting", 0) > 2**28:
                line.append_text(tag(f"starting {gib(g['starting'])} GB", T.MUTED))
                line.append(" ")
            line.append(", ".join(names) or "—", style=T.ICE if names else T.MUTED)
            lines.append(line)
        ram = st.get("ram") or {}
        if ram:
            used = ram["total"] - ram["available"]
            engines = sum(m.get("ram") or 0 for m in st["loaded"])
            lines.append(Text.assemble(
                ("RAM ", f"bold {T.NEON}"), " " * 13, bar(used, ram["total"]),
                f" {gib(used):>5}/{gib(ram['total'])} GB  models {gib(engines)} GB"))
        self.query_one("#gpus", Static).update(Text("\n").join(lines))

        table = self.query_one("#loaded", DataTable)
        row = table.cursor_row
        table.clear()
        now = st["now"]
        for m in st["loaded"]:
            queue = str(m.get("queue") or "") or "-"
            wait = "-" if m.get("oldest_wait") is None else f"{m['oldest_wait']:.1f}s"
            if m["state"] in ("loading", "unloading"):
                table.add_row(m["name"], "", Text(m["state"] + "…", style=T.WARN), queue, wait,
                              *[""] * 9, key=m["name"])
                continue
            state = Text(m["state"] + (f" ({m['inflight']})" if m["inflight"] else ""),
                         style=f"bold {T.OK}" if m["state"] == "busy" else T.MUTED)
            expires = "never" if m["expires_at"] is None else duration(max(0, m["expires_at"] - now))
            notes = Text()
            if m.get("pinned"):
                notes.append("◆ PIN ", style=f"bold {T.HOT}")
            if m.get("auto_placed"):
                notes.append("⇄ moved to fit ", style=T.INFO)
            if m.get("restored_tokens"):
                notes.append(f"↺ restored {m['restored_tokens']} tok ", style=T.OK)
            sess = [x for x in m.get("sessions") or [] if x.get("session")]
            parked = m.get("parked") or {}
            if sess or parked:
                notes.append(f"{len(sess)} conv in slots, {parked.get('slots', 0)} parked ", style=T.VIOLET)
            if m.get("speech"):
                notes.append(f"♪ {m['kind']} · {m.get('source') or ''} ", style=T.INFO)
            if m.get("offloaded"):
                notes.append(f"▤ {size(m['offloaded'])} in RAM ", style=T.EMBER)
            if m.get("ctx_grown"):
                notes.append("⤢ context grown ", style=T.OK)
            if m["pending_restart"]:
                notes.append("⟳ settings changed", style=T.WARN)
            speech_row = bool(m.get("speech"))
            table.add_row(
                m["name"], prio(m.get("priority")), state,
                Text(queue, style=f"bold {T.WARN}" if m.get("queue") else ""), wait,
                ",".join(map(str, m["gpus"])) or "?", size(m["vram"]),
                "-" if speech_row else str(m["ctx_size"]), "-" if speech_row else str(m["slots"]),
                "-" if speech_row or m.get("reuse_pct") is None else f"{m['reuse_pct']:.0f}%",
                "-" if m.get("tok_s") is None else f"{m['tok_s']:.0f}",
                f"{m['rate_per_min']:.1f}" if m.get("rate_per_min") else "-",
                expires, notes, key=m["name"],
            )
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1))
        self.loaded = st["loaded"]
        warm_lines = []
        for w in st.get("warm") or []:
            line = Text.assemble(tag("WARM", T.EMBER), " ", (w["name"], f"bold {T.TEXT}"), sep())
            parked = w.get("parked")
            if parked:
                line.append(f"{parked['slots']} slot(s) parked ({parked['tokens']} tok, {size(parked['bytes'])}"
                            f"{', on disk' if parked['on_disk'] else ''})")
                line.append_text(sep())
            else:
                line.append("no parked cache", style=T.MUTED)
                line.append_text(sep())
            if w.get("residency") is not None:
                line.append(f"weights {100 * w['residency']:.0f}% in page cache")
                line.append_text(sep())
            line.append(f"{duration(w['cooldown_left'])} left", style=T.MUTED)
            warm_lines.append(line)
        if st.get("load_queue"):
            warm_lines.append(Text.assemble(label("loads waiting"), "  ", (", ".join(
                f"{q['priority']} {q['wait']:.0f}s" for q in st["load_queue"]), f"bold {T.WARN}")))
        self.query_one("#warm", Static).update(Text("\n").join(warm_lines))
        r = st["recent"]
        park = st.get("parking") or {}
        parts = [f"{r['requests']} requests", Text(f"{r['failed']} failed", style=T.BAD if r["failed"] else T.MUTED),
                 f"{r['loads']} loads ({r['load_seconds']} s)", f"{r.get('evictions', 0)} evictions"]
        if r["failed_loads"]:
            parts.append(Text(f"{r['failed_loads']} failed loads", style=T.BAD))
        if park.get("enabled"):
            parts.append(f"parked {size(park['ram_bytes'])} of {size(park['budget'])}")
        recent = Text.assemble(label("last 5 min"), "  ")
        recent.append_text(sep().join(Text(p, style=T.MUTED) if isinstance(p, str) else p for p in parts))
        self.query_one("#recent", Static).update(recent)

    @work(exclusive=True, group="models")
    @_quiet_on_exit
    async def refresh_models(self) -> None:
        try:
            self.models = (await self.admin.call("GET", "/admin/models"))["models"]
        except AdminError:
            return
        table = self.query_one("#store", DataTable)
        row = table.cursor_row
        table.clear()
        for m in self.models:
            st, own = m.get("settings") or {}, m.get("overrides") or {}

            def cell(key, text):
                return Text(text, style=f"bold {T.WARN}") if key in own else Text(text)

            temp = m.get("temperature") or ("hot" if m.get("loaded") else "cold")
            temp_text = Text(temp, style=TEMP_STYLE.get(temp, ""))
            if temp == "warm" and m.get("residency") is not None:
                temp_text.append(f" {100 * m['residency']:.0f}%", style=T.MUTED)
            table.add_row(
                m["name"], m["kind"] + (" +vision" if m.get("vision") else "") + (" +draft" if m.get("draft") else ""),
                "HF cache" if m.get("speech") else size(m["size"]), temp_text,
                Text("◆", style=f"bold {T.HOT}") if st.get("pin") else "",
                Text(st.get("priority") or "-", style=(f"bold {T.WARN}" if "priority" in own else
                                                       PRIO_STYLE.get(st.get("priority") or "", ""))),
                cell("device", st.get("device") or "-"),
                cell("ctx_size", "-" if m.get("speech") else str(st.get("ctx_size"))),
                cell("parallel", "-" if m.get("speech") else str(st.get("parallel"))), cell("keep_alive", duration(st.get("keep_alive"))),
                ", ".join(own) or "", key=m["name"],
            )
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1))
        sel = self.query_one("#logsel", Select)
        options = [("server", "")] + [(m["name"], m["name"]) for m in self.models if m["kind"] != "?"]
        if [o[1] for o in options] != getattr(self, "_log_options", None):
            self._log_options = [o[1] for o in options]
            current = sel.value
            sel.set_options(options)
            sel.value = current if current in self._log_options else ""

    @work(exclusive=True, group="requests")
    @_quiet_on_exit
    async def refresh_requests(self) -> None:
        if self.query_one(TabbedContent).active != "requests":
            return
        q = self.query_one("#reqfilter", Input).value.strip()
        try:
            data = await self.admin.call("GET", "/admin/requests", params={"limit": 200} | ({"q": q} if q else {}))
        except AdminError:
            return
        table = self.query_one("#reqs", DataTable)
        table.clear()
        for e in reversed(data["requests"]):
            reused = "-"
            if e.get("cached_tokens", -1) >= 0 and e.get("prompt_tokens"):
                pct = 100 * e["cached_tokens"] / e["prompt_tokens"]
                reused = Text(f"{e['cached_tokens']} ({pct:.0f}%)",
                              style=T.OK if pct >= 80 else T.WARN if pct >= 40 else T.BAD)
            tok_s = f"{1000 * e['gen_tokens'] / e['gen_ms']:.0f}" if e.get("gen_tokens") and e.get("gen_ms") else "-"
            result = Text("✓ ok", style=T.OK) if e["ok"] else Text("✗ " + (e.get("error") or "failed")[:60], style=T.BAD)
            slot = Text("-" if e.get("slot", -1) < 0 else str(e["slot"]))
            if e.get("restored"):
                slot.append(" ⇡", style=T.OK)  # its parked cache came back
            table.add_row(
                clock(e["at"]), e.get("client") or "-", e["model"], prio(e.get("priority")), slot,
                str(e.get("prompt_tokens") or "-"), reused,
                f"{e['wait_s']:.1f}s" if e.get("wait_s") else "-", f"{e['seconds']:.1f}s", tok_s, result,
            )

    @on(Input.Changed, "#reqfilter")
    def filter_changed(self) -> None:
        self.refresh_requests()

    @work(exclusive=True, group="config")
    @_quiet_on_exit
    async def refresh_config(self) -> None:
        try:
            data = await self.admin.call("GET", "/admin/scheduler")
        except AdminError:
            return
        self.scheduler = data
        k = data["knobs"]
        rows = [
            ("default_priority", k["default_priority"], "class of requests no rule matches"),
            ("min_residency", duration(k["min_residency"]), "a model stays this long before the same class may evict it"),
            ("cooldown", duration(k["cooldown"]), "unloaded models stay warm: caches parked, weights cached"),
            ("parking", "on" if k["parking"] else "off", f"save chat slots on unload, restore on load ({k['park_dir']})"),
            ("park_ram_gb", f"{k['park_ram_gb']:g}", "parked caches in RAM; older ones move to disk"),
            ("page_cache_gb", f"{k['page_cache_gb']:g}", "weights of recently unloaded models kept in page cache"),
            ("ram_reserve_gb", f"{k['ram_reserve_gb']:g}", "RAM left free before warming weights"),
            ("move_to_fit", "on" if k["move_to_fit"] else "off", "use another GPU when that avoids an eviction"),
            ("affinity", "on" if k.get("affinity") else "off",
             "each conversation keeps its slot; displaced ones are parked (restart chat models to apply)"),
            ("park_min_tokens", str(k.get("park_min_tokens", "-")), "smaller caches are recomputed, not parked"),
            ("load_wait", duration(k["load_wait"]), "a load waits this long for busy models to finish"),
            # memory congestion (M6)
            ("on_congestion", k.get("on_congestion", "-"), "when a model cannot load: steps in order, refuse last"),
            ("substitute_after", duration(k.get("substitute_after")), "wait for busy models before stepping down"),
            ("substitute_report", k.get("substitute_report", "-"), "a substituted reply names: header (asked) or model"),
            ("breaker_threshold", str(k.get("breaker_threshold", "-")), "failed loads that refuse a model (0: off)"),
            ("breaker_window", duration(k.get("breaker_window")), "failed loads count within this window"),
            ("breaker_cooldown", duration(k.get("breaker_cooldown")), "refused this long, doubling on each reopen"),
            ("safety_adaptive", "on" if k.get("safety_adaptive") else "off", "free memory kept follows estimate errors"),
            ("safety_max_gb", f"{k.get('safety_max_gb', 0):g}", "most kept free per GPU beyond the estimate"),
            ("cpu_kinds", k.get("cpu_kinds") or "none", "kinds that may run on the CPU (unless a model says)"),
            ("cpu_max_gb", f"{k.get('cpu_max_gb', 0):g}", "largest model that may run on the CPU"),
            ("auto_demote", k.get("auto_demote", "-"), "congested model to the CPU: off, suggest, apply"),
            ("auto_demote_threshold", str(k.get("auto_demote_threshold", "-")), "congestion events a day before it"),
            # memory layouts (M7)
            ("offload", k.get("offload", "-"), "experts to RAM rather than unload a model in use: auto, off"),
            ("offload_max_ram_gb", f"{k.get('offload_max_ram_gb', 0):g}", "most weights kept in RAM, all models"),
            ("offload_protect", duration(k.get("offload_protect")), "used this recently: worth keeping loaded"),
            ("ctx_max", str(k.get("ctx_max", "-")), "chat contexts grow on demand up to this"),
            ("congestion_log_days", str(k.get("congestion_log_days", "-")), "days of congestion events kept on disk"),
            ("request_log_days", str(k.get("request_log_days", "-")), "days of the request log (no text); 0: off"),
            ("self_tune", k.get("self_tune", "-"), "rules learned from that log: off, suggest, apply"),
            ("slots_max", str(k.get("slots_max", "-")), "most slots self_tune gives a chat model"),
        ]
        knobs = self.query_one("#knobs", DataTable)
        row = knobs.cursor_row
        knobs.clear()
        for key, value, meaning in rows:
            knobs.add_row(key, Text(str(value), style=f"bold {T.TEXT}"), Text(meaning, style=T.MUTED), key=key)
        self.knob_rows = [r[0] for r in rows]
        if knobs.row_count:
            knobs.move_cursor(row=min(row, knobs.row_count - 1))
        rules = self.query_one("#rules", DataTable)
        row = rules.cursor_row
        rules.clear()
        for r in data["rules"]:
            rules.add_row(str(r["index"]), r.get("client") or "", r.get("addr") or "", r.get("user_agent") or "",
                          r.get("model") or "", prio(r["priority"]), key=str(r["index"]))
        if rules.row_count:
            rules.move_cursor(row=min(row, rules.row_count - 1))
        mp = data.get("model_priorities") or {}
        self.query_one("#pins", Static).update(Text.assemble(
            label("pinned"), "  ", (", ".join(data["pins"]), f"bold {T.HOT}") if data["pins"]
            else ("none (P on a model pins it)", T.MUTED), "\n",
            label("model classes"), "  ", Text(", ".join(f"{n} → {p}" for n, p in mp.items()))
            if mp else ("none (e on a model sets it)", T.MUTED),
            "\n", ("Header X-Sallama-Priority wins over all rules; speech outranks everything.", T.MUTED),
        ))

    @work(exclusive=True, group="log")
    @_quiet_on_exit
    async def refresh_log(self) -> None:
        if self.query_one(TabbedContent).active != "logs":
            return
        source = self.query_one("#logsel", Select).value or ""
        params = {"lines": 300} | ({"model": source} if source else {})
        try:
            data = await self.admin.call("GET", "/admin/logs", params=params)
        except AdminError:
            return
        log = self.query_one("#log", RichLog)
        if source != self.log_source or data["lines"][-1:] != getattr(self, "_last_line", None):
            log.clear()
            for line in data["lines"]:
                log.write(line)
            self.log_source = source
            self._last_line = data["lines"][-1:]

    @on(Select.Changed, "#logsel")
    def log_changed(self) -> None:
        self.refresh_log()

    @work(exclusive=True, group="congestion")
    @_quiet_on_exit
    async def refresh_congestion(self) -> None:
        if self.query_one(TabbedContent).active != "congestion":
            return
        try:
            data = await self.admin.call("GET", "/admin/congestion", params={"since": 86400, "recent": 30})
        except AdminError:
            return
        breakers = {b["model"]: b for b in data.get("breakers") or []}
        head = [label("safety margin"), "  "]
        head += [Text(", ".join(f"GPU{g} {gib(b)} GB" for g, b in sorted(data.get("safety", {}).items())) or "-",
                      style=T.TEXT)]
        reserved = data.get("reserved") or {}
        head += ["   ", label("speech work reserved"), "  ",
                 Text(", ".join(f"GPU{g} {gib(b)} GB" for g, b in sorted(reserved.items())) or "none",
                      style=T.TEXT if reserved else T.MUTED)]
        open_ = [b for b in breakers.values() if b["state"] != "closed"]
        head += ["\n", label("breakers"), "  "]
        head += [Text(", ".join(f"{b['model']} {b['state'].replace('_', '-')}"
                                + (f" {duration(b['retry_after'])}" if b["state"] == "open" else "")
                                for b in open_), style=f"bold {T.BAD}") if open_
                 else Text("all closed", style=T.OK)]
        if data.get("dropped"):
            head += ["   ", tag(f"{data['dropped']} events not written", T.WARN)]
        self.query_one("#cong_head", Static).update(Text.assemble(*head))

        table = self.query_one("#cong", DataTable)
        row = table.cursor_row
        table.clear()
        names = [m["model"] for m in data["models"]] + [k for k in breakers if k not in
                                                         {m["model"] for m in data["models"]}]
        by = {m["model"]: m for m in data["models"]}
        for name in names:
            m = by.get(name) or {"counts": {}, "clients": {}, "estimate_error": {}}
            c = m["counts"]
            b = breakers.get(name)
            state = Text(b["state"].replace("_", "-"), style=f"bold {T.BAD}") if b else Text("-", style=T.MUTED)

            def n(key, bad=False):
                v = c.get(key, 0)
                return Text(str(v) if v else "-", style=(T.BAD if bad else T.WARN) if v else T.MUTED)

            err = max(m["estimate_error"].values(), default=0)
            clients = ", ".join(f"{k} {v}" for k, v in list(m["clients"].items())[:2]) or "-"
            table.add_row(name, state, n("oom_failed", True), n("oom_retry"), n("no_room"), n("thrash"),
                          n("partial_offload"), n("work_oom"), n("substituted"), n("cpu_fallback"),
                          n("refused", True), Text(f"{err / 1e9:+.1f} GB" if err else "-",
                                                   style=T.WARN if err > 5e8 else T.MUTED), clients, key=name)
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1))

        advice = self.query_one("#advice", DataTable)
        row = advice.cursor_row
        advice.clear()
        self.advice = list(data.get("recommendations") or [])
        for i, r in enumerate(self.advice):
            kind = Text(r["kind"], style=f"bold {T.HOT}" if r["kind"] == "demote" else T.TEXT)
            advice.add_row(kind, r["model"], str(r.get("count", "")), Text(r["text"], style=T.MUTED), key=str(i))
        if advice.row_count:
            advice.move_cursor(row=min(row, advice.row_count - 1))

        events = self.query_one("#cevents", DataTable)
        events.clear()
        for e in reversed(data.get("recent") or []):
            what = e["model"] + (f" → {e['partner']}" if e.get("partner") else "")
            events.add_row(clock(e["at"]), Text(e["reason"], style=T.BAD if e["reason"] in
                                                ("oom_failed", "load_wait_timeout", "refused") else T.WARN),
                           what, e.get("client") or "-", Text((e.get("detail") or "")[:90], style=T.MUTED))

    @work(exclusive=True, group="watch")
    @_quiet_on_exit
    async def refresh_watch(self) -> None:
        if self.query_one(TabbedContent).active != "watch":
            return
        try:
            data = await self.admin.call("GET", "/admin/watch")
        except AdminError:
            return
        if not data["enabled"]:
            head = [Text("the daily check is off (sallama watch on)", style=T.MUTED)]
        else:
            head = [label("checked"), "  ", Text(f"{duration(time.time() - data['at'])} ago" if data["at"] else "not yet",
                                                 style=T.TEXT)]
            head += ["   ", label("next"), "  ", Text("running now" if data["running"] else
                                                      f"in {duration(max(0, data['next_at'] - time.time()))}", style=T.TEXT)]
            for name, s in data["sources"].items():
                if s["error"]:
                    head += ["\n", tag(f"{name}: {s['error'][:100]}", T.WARN)]
        self.query_one("#watch_head", Static).update(Text.assemble(*head))
        table = self.query_one("#found", DataTable)
        row = table.cursor_row
        table.clear()
        self.found = data["findings"]
        names = {"update": ("newer build", T.TEXT), "better": ("BETTER", f"bold {T.HOT}"), "look": ("look", T.WARN)}
        for i, x in enumerate(self.found):
            text, style = names[x["level"]]
            table.add_row(Text(text, style=style), x["candidate"], x["model"],
                          f"{gib(x['size'])} GB" if x["size"] else "-", x["fit"] or "-", key=str(i))
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1))
        self.show_finding()
        held = self.query_one("#held", DataTable)
        held.clear()
        for x in data["held_back"]:
            held.add_row(x["candidate"], x["model"], Text(x["reason"], style=T.MUTED))

    @on(DataTable.RowHighlighted, "#found")
    def show_finding(self) -> None:
        table = self.query_one("#found", DataTable)
        text = Text("nothing better found for the models you use", style=T.MUTED)
        if self.found and 0 <= table.cursor_row < len(self.found):
            x = self.found[table.cursor_row]
            text = Text("\n".join([*x["why"], *(f"note: {n}" for n in x["notes"]),
                                   *([f"sallama pull {x['pull']}"] if x["pull"] else [])]), style=T.TEXT)
        self.query_one("#found_why", Static).update(text)

    def finding(self) -> dict | None:
        row = self.query_one("#found", DataTable).cursor_row
        on_tab = self.query_one(TabbedContent).active == "watch"
        return self.found[row] if on_tab and 0 <= row < len(self.found) else None

    @work(group="action")
    async def action_check_models(self) -> None:
        if self.query_one(TabbedContent).active != "watch":
            return
        self.notify("asking the public lists, about half a minute")
        try:
            data = await self.admin.call("POST", "/admin/watch/run")
        except AdminError as exc:
            self.notify(str(exc), title="check failed", severity="error", timeout=8)
            return
        self.notify(f"{len(data['findings'])} found")
        self.refresh_watch()

    @work(group="action")
    async def action_dismiss_finding(self) -> None:
        x = self.finding()
        if x is None:
            return
        try:
            await self.admin.call("POST", "/admin/watch/dismiss", json={"what": x["id"]})
        except AdminError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"{x['candidate']}: dismissed until its next version")
        self.refresh_watch()

    # ── actions ──────────────────────────────────────────────────────────
    def action_tab(self, tab: str) -> None:
        self.query_one(TabbedContent).active = tab
        self.focus_tab(tab)
        if tab == "logs":
            self.refresh_log()
        elif tab == "requests":
            self.refresh_requests()
        elif tab == "config":
            self.refresh_config()
        elif tab == "congestion":
            self.refresh_congestion()
        elif tab == "watch":
            self.refresh_watch()

    @on(TabbedContent.TabActivated)
    def tab_activated(self, event: TabbedContent.TabActivated) -> None:
        self.focus_tab(event.pane.id)

    def focus_tab(self, tab: str | None) -> None:
        target = {"overview": "#loaded", "models": "#store", "requests": "#reqs", "config": "#knobs",
                  "logs": "#log", "congestion": "#cong", "watch": "#found"}.get(tab or "")
        if not target:
            return
        try:  # widgets live on the main screen, not on a dialog that may be open
            widget = self.screen_stack[0].query_one(target)
        except Exception:
            return

        def focus() -> None:
            # Only if the tab is still the open one: focusing a widget opens its
            # tab, so a late focus would go back to the tab just left, that
            # would focus again, and the two would take turns for seconds.
            if self.screen_stack[0].query_one(TabbedContent).active == tab:
                widget.focus()

        self.call_after_refresh(focus)

    def selected(self) -> str | None:
        """Model under the cursor in the visible table."""
        tab = self.query_one(TabbedContent).active
        if tab not in ("overview", "models"):
            return None
        table = self.query_one("#loaded" if tab == "overview" else "#store", DataTable)
        if not table.row_count:
            return None
        return table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value

    def model_info(self, name: str) -> dict | None:
        return next((m for m in self.models if m["name"] == name), None)

    @work(group="action")
    async def admin_action(self, label: str, method: str, path: str, payload: dict) -> None:
        self.notify(f"{label}…", timeout=2)
        try:
            await self.admin.call(method, path, json=payload)
        except AdminError as exc:
            self.notify(str(exc), title=f"{label} failed", severity="error", timeout=8)
            return
        self.notify(f"{label}: done")
        self.refresh_state()
        self.refresh_models()

    def action_load(self) -> None:
        if name := self.selected():
            self.admin_action(f"loading {name}", "POST", "/admin/load", {"model": name})

    def action_unload(self) -> None:
        if name := self.selected():
            self.admin_action(f"unloading {name}", "POST", "/admin/unload", {"model": name})

    def action_reload(self) -> None:
        if name := self.selected():
            self.admin_action(f"reloading {name}", "POST", "/admin/reload", {"model": name})

    def action_edit(self) -> None:
        if self.query_one(TabbedContent).active == "config":
            self.edit_knob()
            return
        name = self.selected()
        info = name and self.model_info(name)
        if not info or info["kind"] == "?":
            return

        def save(changes: dict | None) -> None:
            if changes:
                self.save_settings(name, changes)

        self.push_screen(EditModel(info), save)

    @work(group="action")
    async def save_settings(self, name: str, changes: dict) -> None:
        pending = False
        for key, value in changes.items():
            try:
                r = await self.admin.call("POST", "/admin/set", json={"model": name, "key": key, "value": value})
            except AdminError as exc:
                self.notify(f"{key}: {exc}", title="not saved", severity="error", timeout=8)
                continue
            pending = pending or r["pending_restart"]
        self.notify(f"{name}: saved" + (" — press r to reload with the new settings" if pending else ""))
        self.refresh_models()
        self.refresh_state()

    def action_pin(self) -> None:
        name = self.selected()
        info = name and self.model_info(name)
        if not info or info["kind"] == "?":
            return
        pinned = bool((info.get("settings") or {}).get("pin"))
        self.save_settings(name, {"pin": None if pinned else "on"})

    def edit_knob(self) -> None:
        knobs = self.query_one("#knobs", DataTable)
        if not knobs.row_count:
            return
        key = knobs.coordinate_to_cell_key((knobs.cursor_row, 0)).row_key.value

        def chosen(value: str | None) -> None:
            if value:
                self.set_knob(key, value)

        self.push_screen(AskText(f"New value for {key} ('default' resets it)", "e.g. 2m, 24, on"), chosen)

    @work(group="action")
    async def set_knob(self, key: str, value: str) -> None:
        try:
            await self.admin.call("POST", "/admin/scheduler/set", json={"key": key, "value": value})
        except AdminError as exc:
            self.notify(str(exc), title="not saved", severity="error", timeout=8)
            return
        self.notify(f"{key} saved")
        self.refresh_config()

    def action_add_rule(self) -> None:
        if self.query_one(TabbedContent).active != "config":
            return

        def chosen(text: str | None) -> None:
            if text:
                try:
                    rule = dict(part.split("=", 1) for part in text.split())
                except ValueError:
                    self.notify("write fields as key=value", severity="error")
                    return
                self.priority_action({"action": "add", "rule": rule})

        self.push_screen(AskText("New rule: client=, addr=, user_agent=, model= (globs) and priority=",
                                 "e.g. client=pawn-memory priority=batch"), chosen)

    def action_remove_rule(self) -> None:
        if self.query_one(TabbedContent).active != "config":
            return
        rules = self.query_one("#rules", DataTable)
        if not rules.row_count:
            return
        index = rules.coordinate_to_cell_key((rules.cursor_row, 0)).row_key.value

        def confirmed(yes: bool | None) -> None:
            if yes:
                self.priority_action({"action": "remove", "index": int(index)})

        self.push_screen(Confirm(f"Remove priority rule {index}?"), confirmed)

    @work(group="action")
    async def priority_action(self, payload: dict) -> None:
        try:
            await self.admin.call("POST", "/admin/priority", json=payload)
        except AdminError as exc:
            self.notify(str(exc), title="rule not saved", severity="error", timeout=8)
            return
        self.notify("rules saved")
        self.refresh_config()

    def action_reset_breaker(self) -> None:
        if self.query_one(TabbedContent).active != "congestion":
            return
        table = self.query_one("#cong", DataTable)
        if not table.row_count:
            return
        name = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value

        def confirmed(yes: bool | None) -> None:
            if yes:
                self.congestion_action(f"closing {name}'s breaker", "/admin/congestion/reset", {"model": name})

        self.push_screen(Confirm(f"Close the circuit breaker of {name}? Its next request tries to load it."),
                         confirmed)

    def action_apply_advice(self) -> None:
        if self.query_one(TabbedContent).active != "congestion":
            return
        table = self.query_one("#advice", DataTable)
        if not table.row_count:
            return
        rec = self.advice[int(table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value)]
        if rec.get("kind") != "demote":
            self.notify("only 'demote' recommendations apply by a key; the others say what to change",
                        severity="warning")
            return
        name = rec["model"]

        def confirmed(yes: bool | None) -> None:
            if yes:
                self.congestion_action(f"moving {name} to the CPU", "/admin/congestion/apply", {"model": name})

        self.push_screen(Confirm(f"Move {name} to the CPU for good (device cpu, pinned, saved to the config)?"),
                         confirmed)

    @work(group="action")
    async def congestion_action(self, what: str, path: str, payload: dict) -> None:
        try:
            await self.admin.call("POST", path, json=payload)
        except AdminError as exc:
            self.notify(str(exc), title=f"{what} failed", severity="error", timeout=8)
            return
        self.notify(f"{what}: done")
        self.refresh_congestion()
        self.refresh_state()

    def action_delete(self) -> None:
        name = self.selected()
        if not name or self.query_one(TabbedContent).active != "models":
            return
        info = self.model_info(name) or {}

        def confirmed(yes: bool | None) -> None:
            if yes:
                self.admin_action(f"deleting {name}", "POST", "/admin/delete", {"model": name})

        self.push_screen(Confirm(f"Delete {name} ({size(info.get('size'))}) from disk?"), confirmed)

    def action_pull(self) -> None:
        def chosen(name: str | None) -> None:
            if name:
                self.query_one(TabbedContent).active = "models"
                self.pull_model(name)

        x = self.finding()
        if x is None:
            self.push_screen(AskText("Pull which model?", "e.g. gemma4:e4b-it-qat"), chosen)
        elif not x["pull"]:
            self.notify(f"sallama cannot run {x['candidate']}", severity="warning")
        else:
            size = f" ({gib(x['size'])} GB)" if x["size"] else ""
            self.push_screen(Confirm(f"Pull {x['pull']}{size}? {x['model']} stays as it is."),
                             lambda yes: chosen(x["pull"] if yes else None))

    @work(exclusive=True, group="pull")
    async def pull_model(self, name: str) -> None:
        box = self.query_one("#pull")
        label, progress = self.query_one("#pull_label", Label), self.query_one("#pull_bar", ProgressBar)
        box.add_class("active")
        try:
            async with self.admin.http.stream("POST", "/admin/pull", json={"model": name}) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        self.notify(event["error"], title=f"pull {name} failed", severity="error", timeout=10)
                        return
                    label.update(Text.assemble(("// PULL ", f"bold {T.HOT}"), (name, f"bold {T.NEON}"), "  ",
                                               (event["status"], T.MUTED)))
                    if event.get("total"):
                        progress.update(total=event["total"], progress=event.get("completed", 0))
            self.notify(f"pulled {name}")
        except httpx.TransportError as exc:
            self.notify(str(exc), title="pull failed", severity="error")
        finally:
            box.remove_class("active")
            self.refresh_models()


def run(settings: Settings) -> int:
    SallamaTop(settings).run()
    return 0

