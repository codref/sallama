"""``sallm-server top``: monitor and manage a running server from a terminal.

A client of the admin API (Unix socket); it reads and changes nothing else.
Tabs: Overview (GPUs, RAM, loaded models with queues, warm models, recent
counts), Models (store, settings, temperature; load/unload/reload/edit/pin/
pull/delete), Requests (live list, filter by model or client), Config
(priority rules, pins, scheduler knobs), Logs (server or one model).
"""

from __future__ import annotations

import json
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

from .config import Settings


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
    style = "green" if frac < 0.7 else "yellow" if frac < 0.9 else "red"
    return Text("█" * filled, style=style) + Text("░" * (width - filled), style="grey37")


# ── admin client ─────────────────────────────────────────────────────────────

class AdminError(Exception):
    pass


class Admin:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.socket = settings.admin_socket
        self.http = httpx.AsyncClient(
            transport=transport or httpx.AsyncHTTPTransport(uds=str(self.socket)),
            base_url="http://sallm", timeout=600,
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
        with Vertical(classes="dialog"):
            yield Label(self.question)
            with Horizontal(classes="buttons"):
                yield Button("Yes", variant="error", id="yes")
                yield Button("No", id="no")

    @on(Button.Pressed)
    def done(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class AskText(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, question: str, placeholder: str = ""):
        super().__init__()
        self.question, self.placeholder = question, placeholder

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self.question)
            yield Input(placeholder=self.placeholder)
            with Horizontal(classes="buttons"):
                yield Button("OK", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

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
]

PRIO_STYLE = {"speech": "bold magenta", "interactive": "bold green", "helper": "cyan", "batch": "grey62"}


def prio(p: str | None) -> Text:
    return Text(p or "-", style=PRIO_STYLE.get(p or "", ""))


TEMP_STYLE = {"hot": "bold red", "warm": "yellow", "cold": "grey50"}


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
        with Vertical(classes="dialog wide"):
            yield Label(f"[b]{self.model['name']}[/b] · {self.model['kind']} · empty field = default")
            with Grid(classes="form"):
                for key, help_text in EDITABLE:
                    yield Label(key)
                    value = own.get(key)
                    shown = "" if value is None else str(value)
                    default = eff.get(key)
                    yield Input(shown, placeholder=f"default: {duration(default) if key == 'keep_alive' else default}",
                                id=f"f_{key}", tooltip=help_text)
            yield Label("device, ctx_size, parallel apply on next load (r reloads); keep_alive, priority at once.",
                        classes="hint")
            with Horizontal(classes="buttons"):
                yield Button("Save", variant="primary", id="save")
                yield Button("Cancel", id="cancel")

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

class SallmTop(App):
    TITLE = "sallm-server"
    CSS = """
    #status { height: 1; padding: 0 1; background: $boost; }
    #gpus { height: auto; padding: 1 1 0 1; }
    #recent { height: 1; padding: 0 1; color: $text-muted; }
    #warm { height: auto; max-height: 6; padding: 0 1; }
    #reqbar { height: auto; }
    #reqbar Input { width: 40; }
    #knobs { height: auto; max-height: 12; }
    #rules { height: 1fr; }
    .section { padding: 1 1 0 1; text-style: bold; }
    DataTable { height: 1fr; }
    #pull { height: auto; display: none; padding: 0 1; }
    #pull.active { display: block; }
    #logbar { height: auto; }
    #logbar Select { width: 50; }
    RichLog { height: 1fr; }
    .dialog { width: 70; height: auto; padding: 1 2; border: thick $accent; background: $surface; }
    .dialog.wide { width: 90; }
    .form { grid-size: 2; grid-columns: 14 1fr; grid-rows: 3; height: auto; margin: 1 0; }
    .form Label { padding: 1 0; }
    .hint { color: $text-muted; }
    .buttons { height: auto; align-horizontal: right; margin-top: 1; }
    .buttons Button { margin-left: 1; }
    ModalScreen { align: center middle; }
    """
    BINDINGS = [
        Binding("1", "tab('overview')", "Overview"),
        Binding("2", "tab('models')", "Models"),
        Binding("3", "tab('requests')", "Requests"),
        Binding("4", "tab('config')", "Config"),
        Binding("5", "tab('logs')", "Logs"),
        Binding("l", "load", "Load"),
        Binding("u", "unload", "Unload"),
        Binding("r", "reload", "Reload"),
        Binding("e", "edit", "Edit"),
        Binding("P", "pin", "Pin"),
        Binding("a", "add_rule", "Add rule", show=False),
        Binding("x", "remove_rule", "Remove rule", show=False),
        Binding("p", "pull", "Pull"),
        Binding("d", "delete", "Delete"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__()
        self.admin = Admin(settings, transport)
        self.models: list[dict] = []
        self.loaded: list[dict] = []
        self.log_source = ""

    def compose(self) -> ComposeResult:
        yield Static("connecting…", id="status")
        with TabbedContent(initial="overview"):
            with TabPane("Overview", id="overview"):
                yield Static(id="gpus")
                yield DataTable(id="loaded", cursor_type="row", zebra_stripes=True)
                yield Static(id="warm")
                yield Static(id="recent")
            with TabPane("Models", id="models"):
                with Vertical(id="pull"):
                    yield Label("", id="pull_label")
                    yield ProgressBar(id="pull_bar", show_eta=False)
                yield DataTable(id="store", cursor_type="row", zebra_stripes=True)
            with TabPane("Requests", id="requests"):
                with Horizontal(id="reqbar"):
                    yield Input(placeholder="filter: model or client", id="reqfilter")
                yield DataTable(id="reqs", cursor_type="row", zebra_stripes=True)
            with TabPane("Config", id="config"):
                yield Static("Scheduler  (e edits the selected value)", classes="section")
                yield DataTable(id="knobs", cursor_type="row")
                yield Static("Priority rules  (a adds, x removes; first match wins, client rules before model rules)",
                             classes="section")
                yield DataTable(id="rules", cursor_type="row", zebra_stripes=True)
                yield Static(id="pins")
            with TabPane("Logs", id="logs"):
                with Horizontal(id="logbar"):
                    yield Select([("server", "")], value="", allow_blank=False, id="logsel")
                yield RichLog(id="log", wrap=False, highlight=False, max_lines=2000)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#loaded", DataTable).add_columns(
            "MODEL", "PRIO", "STATE", "QUEUE", "WAIT", "GPU", "VRAM", "CTX", "SLOTS", "REUSE", "TOK/S",
            "REQ/MIN", "UNLOADS IN", "")
        self.query_one("#store", DataTable).add_columns(
            "MODEL", "KIND", "SIZE", "TEMP", "PIN", "PRIO", "DEVICE", "CTX", "SLOTS", "KEEP", "CHANGED")
        self.query_one("#reqs", DataTable).add_columns(
            "TIME", "CLIENT", "MODEL", "PRIO", "PROMPT", "REUSED", "WAIT", "TIME", "TOK/S", "RESULT")
        self.query_one("#knobs", DataTable).add_columns("SETTING", "VALUE", "MEANING")
        self.query_one("#rules", DataTable).add_columns("#", "CLIENT", "ADDRESS", "USER AGENT", "MODEL", "CLASS")
        self.knob_rows: list[str] = []
        self.refresh_state()
        self.refresh_models()
        self.set_interval(1.0, self.refresh_requests)
        self.set_interval(3.0, self.refresh_config)
        self.set_interval(1.0, self.refresh_state)
        self.set_interval(5.0, self.refresh_models)
        self.set_interval(2.0, self.refresh_log)
        self.focus_tab("overview")

    # ── polling ──────────────────────────────────────────────────────────
    @work(exclusive=True, group="state")
    @_quiet_on_exit
    async def refresh_state(self) -> None:
        status = self.query_one("#status", Static)
        try:
            st = await self.admin.call("GET", "/admin/state")
        except AdminError as exc:
            status.update(Text(f"✗ {exc} — retrying", style="bold red"))
            return
        up = duration(st["now"] - st["started_at"])
        config = st["config_path"].replace(str(Path.home()), "~", 1)
        line = Text.assemble(("sallm-server ", "bold"), f"{st['version']} · up {up} · {st['listen']} · config {config}")
        line.no_wrap, line.overflow = True, "ellipsis"
        status.update(line)

        lines = []
        for g in st["gpus"]:
            names = [m["name"] for m in st["loaded"] if g["index"] in (m.get("gpus") or [])]
            line = Text.assemble(
                (f"GPU{g['index']} {g['name']:<12}", "bold"), " ", bar(g["used"], g["total"]),
                f" {gib(g['used']):>5}/{gib(g['total'])} GB  {g['util'] if g['util'] is not None else '?':>3}%  "
                f"{g['temp'] if g['temp'] is not None else '?'}°C  ",
            )
            if g["others"] > 2**28:
                line.append(f"[other processes {gib(g['others'])} GB] ", style="yellow")
            line.append(", ".join(names) or "—", style="cyan")
            lines.append(line)
        ram = st.get("ram") or {}
        if ram:
            used = ram["total"] - ram["available"]
            engines = sum(m.get("ram") or 0 for m in st["loaded"])
            lines.append(Text.assemble(
                ("RAM ", "bold"), " " * 13, bar(used, ram["total"]),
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
                table.add_row(m["name"], "", Text(m["state"] + "…", style="yellow"), queue, wait,
                              *[""] * 9, key=m["name"])
                continue
            state = Text(m["state"] + (f" ({m['inflight']})" if m["inflight"] else ""),
                         style="green" if m["state"] == "busy" else "")
            expires = "never" if m["expires_at"] is None else duration(max(0, m["expires_at"] - now))
            notes = Text()
            if m.get("pinned"):
                notes.append("📌 ")
            if m.get("auto_placed"):
                notes.append("moved to fit ", style="cyan")
            if m.get("restored_tokens"):
                notes.append(f"restored {m['restored_tokens']} tok ", style="green")
            if m["pending_restart"]:
                notes.append("⟳ settings changed", style="yellow")
            table.add_row(
                m["name"], prio(m.get("priority")), state,
                Text(queue, style="bold yellow" if m.get("queue") else ""), wait,
                ",".join(map(str, m["gpus"])) or "?", size(m["vram"]),
                str(m["ctx_size"]), str(m["slots"]),
                "-" if m.get("reuse_pct") is None else f"{m['reuse_pct']:.0f}%",
                "-" if m.get("tok_s") is None else f"{m['tok_s']:.0f}",
                f"{m['rate_per_min']:.1f}" if m.get("rate_per_min") else "-",
                expires, notes, key=m["name"],
            )
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1))
        self.loaded = st["loaded"]
        warm_lines = []
        for w in st.get("warm") or []:
            line = Text.assemble(("warm ", "yellow"), (w["name"], "bold"), " · ")
            parked = w.get("parked")
            if parked:
                line.append(f"{parked['slots']} slot(s) parked ({parked['tokens']} tok, {size(parked['bytes'])}"
                            f"{', on disk' if parked['on_disk'] else ''}) · ")
            else:
                line.append("no parked cache · ", style="grey50")
            if w.get("residency") is not None:
                line.append(f"weights {100 * w['residency']:.0f}% in page cache · ")
            line.append(f"{duration(w['cooldown_left'])} left")
            warm_lines.append(line)
        if st.get("load_queue"):
            warm_lines.append(Text(f"loads waiting: " + ", ".join(
                f"{q['priority']} {q['wait']:.0f}s" for q in st["load_queue"]), style="bold yellow"))
        self.query_one("#warm", Static).update(Text("\n").join(warm_lines))
        r = st["recent"]
        park = st.get("parking") or {}
        self.query_one("#recent", Static).update(
            f"last 5 min: {r['requests']} requests · {r['failed']} failed · "
            f"{r['loads']} loads ({r['load_seconds']} s) · {r.get('evictions', 0)} evictions"
            + (f" · {r['failed_loads']} failed loads" if r["failed_loads"] else "")
            + (f" · parked {size(park['ram_bytes'])} of {size(park['budget'])}" if park.get("enabled") else ""))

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
                return Text(text, style="bold yellow") if key in own else Text(text)

            temp = m.get("temperature") or ("hot" if m.get("loaded") else "cold")
            temp_text = Text(temp, style=TEMP_STYLE.get(temp, ""))
            if temp == "warm" and m.get("residency") is not None:
                temp_text.append(f" {100 * m['residency']:.0f}%", style="grey62")
            table.add_row(
                m["name"], m["kind"] + (" +vision" if m.get("vision") else "") + (" +draft" if m.get("draft") else ""),
                size(m["size"]), temp_text,
                Text("📌") if st.get("pin") else "",
                Text(st.get("priority") or "-", style=("bold yellow" if "priority" in own else
                                                       PRIO_STYLE.get(st.get("priority") or "", ""))),
                cell("device", st.get("device") or "-"), cell("ctx_size", str(st.get("ctx_size"))),
                cell("parallel", str(st.get("parallel"))), cell("keep_alive", duration(st.get("keep_alive"))),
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
                              style="green" if pct >= 80 else "yellow" if pct >= 40 else "red")
            tok_s = f"{1000 * e['gen_tokens'] / e['gen_ms']:.0f}" if e.get("gen_tokens") and e.get("gen_ms") else "-"
            result = Text("ok", style="green") if e["ok"] else Text((e.get("error") or "failed")[:60], style="red")
            table.add_row(
                clock(e["at"]), e.get("client") or "-", e["model"], prio(e.get("priority")),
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
            ("load_wait", duration(k["load_wait"]), "a load waits this long for busy models to finish"),
        ]
        knobs = self.query_one("#knobs", DataTable)
        row = knobs.cursor_row
        knobs.clear()
        for key, value, meaning in rows:
            knobs.add_row(key, Text(str(value), style="bold"), Text(meaning, style="grey62"), key=key)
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
            ("Pinned: ", "bold"), ", ".join(data["pins"]) or "none (P on a model pins it)", "\n",
            ("Model classes: ", "bold"), ", ".join(f"{n} → {p}" for n, p in mp.items()) or "none (e on a model sets it)",
            "\n", ("Header X-Sallm-Priority wins over all rules; speech outranks everything.", "grey62"),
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

    @on(TabbedContent.TabActivated)
    def tab_activated(self, event: TabbedContent.TabActivated) -> None:
        self.focus_tab(event.pane.id)

    def focus_tab(self, tab: str | None) -> None:
        target = {"overview": "#loaded", "models": "#store", "requests": "#reqs", "config": "#knobs",
                  "logs": "#log"}.get(tab or "")
        if not target:
            return
        try:  # widgets live on the main screen, not on a dialog that may be open
            widget = self.screen_stack[0].query_one(target)
        except Exception:
            return
        self.call_after_refresh(widget.focus)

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

        self.push_screen(AskText("Pull which model?", "e.g. gemma4:e4b-it-qat"), chosen)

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
                    label.update(f"pull {name}: {event['status']}")
                    if event.get("total"):
                        progress.update(total=event["total"], progress=event.get("completed", 0))
            self.notify(f"pulled {name}")
        except httpx.TransportError as exc:
            self.notify(str(exc), title="pull failed", severity="error")
        finally:
            box.remove_class("active")
            self.refresh_models()


def run(settings: Settings) -> int:
    SallmTop(settings).run()
    return 0

